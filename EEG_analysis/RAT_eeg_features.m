% =====================================================================
% RAT_eeg_features.m
% ---------------------------------------------------------------------
% Extracts EEG features from the cleaned RAT recordings (PostICA_*.set from
% RAT_preprocessing.m). Statistics are done in R (EEG_stats.Rmd) so that the
% EEG uses the same models as the behavioural analysis.
%
% Replaces RAT_bandpower_analysis_1.m (now in legacy/). Changes:
%   * Windows (see utils/rat_trial_windows.m)
%       - think   : prompt + 0.5 s -> keypress - 0.5 s. Skips the visual
%                   evoked response at prompt onset, which psilocybin alters.
%       - preresp : last 2 s of the think window (response-locked).
%       - fix     : pre-trial fixation (codes 200 -> 201) = task baseline.
%       - Windows containing a 'boundary' (data removed by ASR) are dropped.
%       - Minimum window = 1 s, so every Welch estimate has 1 Hz resolution.
%   * Task-related power: think/preresp power relative to the session's mean
%     fixation spectrum (dB), alongside absolute power. Psilocybin lowers
%     power broadband, so absolute power alone confounds task effects with
%     the drug's global spectral shift.
%   * Regions of interest instead of the whole-scalp average:
%       FM (frontal-midline: Fz FCz Cz)  -> theta, cognitive control
%       POST (posterior)                 -> alpha
%       RTEMP (right temporal)           -> pre-insight alpha (Jung-Beeman 2004)
%       ALL (all scalp channels)
%   * Lempel-Ziv complexity (Schartner et al. 2017 normalisation) in fixed
%     2-s segments of the think window, so complexity is comparable across
%     conditions despite different thinking times.
%   * ROI spectra exported for aperiodic (1/f) fitting in Python
%     (fit_aperiodic.py), separating periodic theta/alpha from the
%     aperiodic exponent (an E/I-balance index).
%   * Trial-level table keyed by ORIGINAL trial number (from EEG.urevent),
%     for later joining with trial-level RAT behaviour (correct / insight).
%
% Outputs (RESULTS_DIR):
%   eeg_session_bandpower.csv  subject x session x window x ROI x band
%   eeg_channel_bandpower.csv  same per channel (topographies)
%   eeg_session_lzc.csv        subject x session x ROI
%   eeg_roi_spectra.csv        subject x session x window x ROI x freq
%   eeg_trial_features.csv     subject x session x trial x ROI (think window)
%   eeg_session_info.csv       trial counts / durations per session
% =====================================================================

clearvars;
eeglab_path = '/usr/local/MATLAB/R2024b/toolbox/eeglab/eeglab2024.2';
addpath(eeglab_path);
addpath(fullfile(fileparts(mfilename('fullpath')), 'utils'));
eeglab nogui;

% ---- paths ----
OutputBase  = '/data2/2104/source_data/outputs/RAT_preprocessing/run_20260810';  % switch to run_20261123_ica1hz after re-preprocessing
ALLOC_XLSX  = '/data2/2104/AnalysisScripts/Allocations.xlsx';
RESULTS_DIR = fullfile(OutputBase, 'features');
if ~exist(RESULTS_DIR, 'dir'), mkdir(RESULTS_DIR); end

% ---- event codes (task's RATtrialstructure.m) ----
C.FIXSTART = 200; C.FIXEND = 201; C.IDEA = 202; C.SPEAK = 203;

% ---- window parameters ----
P.STIM_SKIP_S   = 0.5;   % skip visual evoked response after prompt onset
P.SPEECH_PREP_S = 0.5;   % trim pre-articulatory preparation before keypress
P.MIN_WIN_S     = 1.0;   % = Welch window, so resolution is always 1 Hz
P.MAX_THINK_S   = 60;    % set to the RAT response time limit; a missed 203 is
                         % already handled (203 must come before the next 202)
P.PRERESP_S     = 2.0;   % response-locked window length
P.MIN_FIX_S     = 1.0;

% ---- spectral parameters ----
WELCH_WIN_S = 1.0; WELCH_OVLP = 0.5;
FGRID = 1:45;            % Hz, 1-Hz bins
BANDS = { 'delta',[1 4]; 'theta',[4 8]; 'alpha',[8 13]; 'beta',[13 30]; 'gamma',[30 45] };

% ---- ROIs (BioSemi 64, 10-20 labels) ----
ROIS = struct( ...
  'name',  {'FM', 'POST', 'RTEMP', 'ALL'}, ...
  'chans', {{'Fz','FCz','Cz'}, ...
            {'Pz','POz','Oz','P3','P4','PO3','PO4','O1','O2'}, ...
            {'T8','TP8','FT8','C6','CP6'}, ...
            {}});                                  % {} = all scalp channels

% ---- Lempel-Ziv ----
LZ_SEG_S = 2.0;  LZ_NSHUF = 3;  rng(2104);

% ---- sessions to EXCLUDE (from QC review) ----
EXCLUDE = { 16,'ses-1'; 16,'ses-2'; 21,'ses-2'; 19,'ses-2'; 60,'ses-0' };

% ---- allocation: Session(1/2/3) -> EEG folder ses-(0/1/2) ----
alloc = readtable(ALLOC_XLSX);
alloc.Properties.VariableNames = matlab.lang.makeValidName(alloc.Properties.VariableNames);
pidCol  = find(contains(lower(alloc.Properties.VariableNames),'partic'),1);
doseCol = find(contains(lower(alloc.Properties.VariableNames),'dose'),1);
sesCol  = find(contains(lower(alloc.Properties.VariableNames),'session'),1);
allocPID = alloc{:,pidCol}; allocDose = string(alloc{:,doseCol}); allocSes = alloc{:,sesCol};
cond = strings(size(allocDose));
cond(contains(lower(allocDose),'placebo'))  = "placebo";
cond(contains(lower(allocDose),'baseline')) = "baseline";
cond(contains(allocDose,'mg'))              = "drug";

bandNames = string(BANDS(:,1))';
allWins   = {'fix','think','preresp'};       % char field names for struct S

% ---- quick test mode: process only these subject numbers ([] = all) ----
ONLY_SUBJECTS = [];      % e.g. [5 10] for a first check before the full batch

% accumulators (cell rows -> tables at the end)
rowsBand = {}; rowsChan = {}; rowsLZ = {}; rowsSpec = {}; rowsTrial = {}; rowsInfo = {};

sets = dir(fullfile(OutputBase, '**', 'PostICA_*.set'));
fprintf('Found %d PostICA sets.\n', numel(sets));

for i = 1:numel(sets)
    setFolder = sets(i).folder; setName = sets(i).name;
    [sesPath, sessionName] = fileparts(setFolder);
    [~, subjectID] = fileparts(sesPath);
    subjNum = mod(str2double(regexp(subjectID,'\d+','match','once')), 10000);
    if ~isempty(ONLY_SUBJECTS) && ~ismember(subjNum, ONLY_SUBJECTS), continue; end

    if any(cellfun(@(n,s) n==subjNum && strcmp(s,sessionName), EXCLUDE(:,1), EXCLUDE(:,2)))
        fprintf('  [skip QC] %s / %s\n', subjectID, sessionName); continue;
    end
    allocSessNum = str2double(regexp(sessionName,'\d+','match','once')) + 1;
    aRow = find(allocPID==subjNum & allocSes==allocSessNum, 1);
    if isempty(aRow), fprintf('  [no alloc] %s / %s\n', subjectID, sessionName); continue; end
    thisCond = cond(aRow);
    fprintf('  [%2d/%2d] %s / %s -> %s\n', i, numel(sets), subjectID, sessionName, thisCond);

    try
        EEG = pop_loadset('filename', setName, 'filepath', setFolder);
        fs = EEG.srate;
        chans = 1:min(64, EEG.nbchan);
        labels = string({EEG.chanlocs(chans).labels});

        [codes, lats, isB, trialNo] = eeg_event_codes(EEG, C.IDEA);
        W = rat_trial_windows(codes, lats, isB, trialNo, fs, C, P);

        % ROI channel indices for this file
        roiIdx = cell(1, numel(ROIS));
        for r = 1:numel(ROIS)
            if isempty(ROIS(r).chans), roiIdx{r} = 1:numel(chans);
            else, roiIdx{r} = find(ismember(lower(labels), lower(string(ROIS(r).chans))));
            end
            if numel(roiIdx{r}) < numel(ROIS(r).chans)
                warning('  ROI %s: found %d of %d channels (labels: %s ...) -- check channel names', ...
                    ROIS(r).name, numel(roiIdx{r}), numel(ROIS(r).chans), strjoin(labels(1:min(5,end)), ' '));
            end
        end

        % ---- per-window spectra: trials x chan x freq (linear power)
        S = struct();
        for wc = allWins
            wt = wc{1};
            segs = reshape([W.(wt)], 2, [])';
            ok = all(~isnan(segs), 2);
            S.(wt).idx   = find(ok);               % index into W
            S.(wt).trial = [W(ok).trial];
            S.(wt).psd = trial_spectra(EEG.data(chans,:), segs(ok,:), fs, WELCH_WIN_S, WELCH_OVLP, FGRID);
        end
        nFix = numel(S.fix.trial);
        if nFix == 0
            warning('  no usable fixation windows -- relative power will be NaN');
            fixMean = nan(numel(chans), numel(FGRID));
        else
            fixMean = squeeze(mean(S.fix.psd, 1, 'omitnan'));        % chan x freq
            if isvector(fixMean), fixMean = fixMean(:)'; end
        end

        for wc = allWins
            wt = wc{1};
            nT = numel(S.(wt).trial);
            if nT == 0, continue; end
            M = squeeze(mean(S.(wt).psd, 1, 'omitnan'));            % chan x freq
            if isvector(M), M = M(:)'; end
            for b = 1:numel(bandNames)
                fb = FGRID >= BANDS{b,2}(1) & FGRID < BANDS{b,2}(2);
                absCh = mean(M(:,fb), 2);
                relCh = 10*log10(absCh ./ mean(fixMean(:,fb), 2));
                for c = 1:numel(chans)
                    rowsChan(end+1,:) = {subjectID, subjNum, sessionName, thisCond, string(wt), ...
                        labels(c), bandNames(b), 10*log10(absCh(c)), relCh(c), nT}; %#ok<SAGROW>
                end
                for r = 1:numel(ROIS)
                    ci = roiIdx{r}; if isempty(ci), continue; end
                    a = mean(absCh(ci)); f0 = mean(mean(fixMean(ci,fb), 2));
                    rowsBand(end+1,:) = {subjectID, subjNum, sessionName, thisCond, string(wt), ...
                        string(ROIS(r).name), bandNames(b), 10*log10(a), 10*log10(a/f0), nT, ...
                        numel(ci)}; %#ok<SAGROW>
                end
            end
            % ROI spectra for aperiodic fitting
            for r = 1:numel(ROIS)
                ci = roiIdx{r}; if isempty(ci), continue; end
                spec = mean(M(ci,:), 1);
                for k = 1:numel(FGRID)
                    rowsSpec(end+1,:) = {subjectID, subjNum, sessionName, thisCond, string(wt), ...
                        string(ROIS(r).name), FGRID(k), spec(k), nT}; %#ok<SAGROW>
                end
            end
        end

        % ---- trial-level ROI band power (think window, dB) + LZc
        segLen = round(LZ_SEG_S * fs);
        lzSum = zeros(1, numel(ROIS)); lzN = 0;
        thinkTrials = S.think.trial;
        for t = 1:numel(thinkTrials)
            w = W(S.think.idx(t));
            % LZc on non-overlapping fixed-length segments of this think window
            nSeg = floor((w.think(2) - w.think(1) + 1) / segLen);
            lzTrial = nan(1, numel(ROIS));
            if nSeg > 0
                chLZ = zeros(numel(chans), nSeg);
                for sg = 1:nSeg
                    a0 = w.think(1) + (sg-1)*segLen;
                    X = double(EEG.data(chans, a0:a0+segLen-1));
                    for c = 1:numel(chans), chLZ(c,sg) = lzc_normalized(X(c,:), LZ_NSHUF); end
                end
                chMean = mean(chLZ, 2);
                for r = 1:numel(ROIS)
                    if ~isempty(roiIdx{r}), lzTrial(r) = mean(chMean(roiIdx{r})); end
                end
                lzSum = lzSum + lzTrial * nSeg; lzN = lzN + nSeg;
            end
            Pt = squeeze(S.think.psd(t,:,:));                       % chan x freq
            if isvector(Pt), Pt = Pt(:)'; end
            for r = 1:numel(ROIS)
                ci = roiIdx{r}; if isempty(ci), continue; end
                bp = nan(1, numel(bandNames));
                for b = 1:numel(bandNames)
                    fb = FGRID >= BANDS{b,2}(1) & FGRID < BANDS{b,2}(2);
                    bp(b) = 10*log10(mean(mean(Pt(ci,fb), 2)));
                end
                rowsTrial(end+1,:) = [{subjectID, subjNum, sessionName, thisCond, ...
                    thinkTrials(t), w.rt_s, w.think_s, string(ROIS(r).name)}, ...
                    num2cell(bp), {lzTrial(r), nSeg}]; %#ok<SAGROW>
            end
        end
        if lzN > 0
            for r = 1:numel(ROIS)
                rowsLZ(end+1,:) = {subjectID, subjNum, sessionName, thisCond, ...
                    string(ROIS(r).name), lzSum(r)/lzN, lzN}; %#ok<SAGROW>
            end
        end

        urOK = isfield(EEG,'urevent') && ~isempty(EEG.urevent);
        st = {W.think_status};
        rowsInfo(end+1,:) = {subjectID, subjNum, sessionName, thisCond, numel(W), ...
            sum([W.responded]), numel(S.think.trial), numel(S.preresp.trial), nFix, ...
            mean([W.think_s], 'omitnan'), median([W.rt_s], 'omitnan'), max([W.rt_s]), ...
            sum(strcmp(st,'boundary')), sum(strcmp(st,'too_short')), sum(strcmp(st,'too_long')), ...
            lzN, urOK, string(setName)}; %#ok<SAGROW>
    catch err
        warning('  failed on %s (%s)', setName, err.message);
    end
end

% ---- write tables ----
id = {'subject','subjNum','session','condition'};
writetable(cell2table(rowsBand, 'VariableNames', [id, {'window','roi','band','power_dB','rel_fix_dB','n_trials','n_chans'}]), ...
    fullfile(RESULTS_DIR, 'eeg_session_bandpower.csv'));
writetable(cell2table(rowsChan, 'VariableNames', [id, {'window','channel','band','power_dB','rel_fix_dB','n_trials'}]), ...
    fullfile(RESULTS_DIR, 'eeg_channel_bandpower.csv'));
writetable(cell2table(rowsLZ, 'VariableNames', [id, {'roi','lzc','n_segments'}]), ...
    fullfile(RESULTS_DIR, 'eeg_session_lzc.csv'));
writetable(cell2table(rowsSpec, 'VariableNames', [id, {'window','roi','freq','power','n_trials'}]), ...
    fullfile(RESULTS_DIR, 'eeg_roi_spectra.csv'));
writetable(cell2table(rowsTrial, 'VariableNames', [id, {'trial','rt_s','think_s','roi'}, ...
    cellstr("think_" + bandNames + "_dB"), {'lzc','n_lz_segments'}]), ...
    fullfile(RESULTS_DIR, 'eeg_trial_features.csv'));
writetable(cell2table(rowsInfo, 'VariableNames', [id, {'n_prompts','n_responded','n_think', ...
    'n_preresp','n_fix','mean_think_s','median_rt_s','max_rt_s','drop_boundary','drop_too_short', ...
    'drop_too_long','n_lz_segments','urevent_ok','file'}]), ...
    fullfile(RESULTS_DIR, 'eeg_session_info.csv'));
fprintf('\nFeatures written to %s\nNext: python fit_aperiodic.py, then EEG_stats.Rmd\n', RESULTS_DIR);


% =====================================================================
function P = trial_spectra(data, segs, fs, winS, ovlp, fgrid)
% PSD per trial window per channel, interpolated onto fgrid (1-Hz bins).
% Returns trials x chans x freqs (linear power).
nT = size(segs,1); nC = size(data,1);
P = nan(nT, nC, numel(fgrid));
for t = 1:nT
    X = data(:, segs(t,1):segs(t,2));
    for c = 1:nC
        [pxx, f] = local_welch(X(c,:), fs, winS, ovlp);
        P(t,c,:) = interp1(f, pxx, fgrid, 'linear', NaN);
    end
end
end
