% =====================================================================
% RAT_eeg_features.m
% ---------------------------------------------------------------------
% Extracts EEG features from the cleaned RAT recordings (PostICA_*.set from
% RAT_preprocessing.m). Statistics are done in R (EEG_stats.Rmd) so that the
% EEG uses the same models as the behavioural analysis.
%
% Replaces RAT_bandpower_analysis_1.m (now in legacy/).
%
% Windows (utils/rat_trial_windows.m):
%   think_all  : thinking epoch after EVERY test prompt, responded or not:
%                prompt + 0.5 s -> keypress - 0.5 s (responded) or -> prompt + 30 s
%                (timeouts; the task deadline). Analysis 1: all trials.
%   Practice prompts (the 5 before the 30 test trials, same trigger codes) are
%   excluded. Timing follows RATgame/RATtrialstructure.m (see utils).
%   Trials are numbered from the ORIGINAL event list (EEG.urevent), so numbering
%   is unaffected by ASR removing data. A trial is lost if its prompt onset
%   (202) fell inside removed data (drop_onset_removed), or if its response
%   keypress (203) did (drop_response_lost: the epoch end is unknown).
%   If n_prompts_recorded < 35 the recording started late or ended early;
%   check those sessions before joining trial-level behaviour.
%   think_resp : the same epochs, responded trials only. Analysis 2 (with the
%                >= 10-trial rule applied in EEG_stats.Rmd).
%   preresp    : last 2 s before keypress - 0.5 s (responded trials).
%   fix        : pre-trial fixation (200 + 0.5 s -> 201; fixation lasts 4-5 s).
%   Thinking epochs are split at 'boundary' events (data removed by ASR) and
%   every unbroken piece >= 1 s is used, so a short cut no longer discards the
%   whole trial. Minimum piece = 1 s = Welch window (1-Hz resolution).
%
% Features: absolute and fixation-relative band power per channel and per ROI
% (FM = Fz FCz Cz; POST; RTEMP; ALL), Lempel-Ziv complexity in fixed 2-s
% segments (Schartner et al. 2017), ROI spectra for aperiodic fitting
% (fit_aperiodic.py), and a trial-level table keyed by the ORIGINAL trial
% number (EEG.urevent) for joining with trial-level behaviour.
%
% Session exclusions are NOT applied here: every session is extracted and the
% exclusion rules are applied in EEG_stats.Rmd (channels from QC_summary.csv,
% trial counts from eeg_session_info.csv).
%
% Outputs (RESULTS_DIR):
%   eeg_session_bandpower.csv  subject x session x window x ROI x band
%   eeg_channel_bandpower.csv  same per channel (topographies)
%   eeg_session_lzc.csv        subject x session x window x ROI
%   eeg_roi_spectra.csv        subject x session x window x ROI x freq
%   eeg_trial_features.csv     subject x session x trial x ROI (thinking epoch)
%   eeg_session_info.csv       trial counts, drop reasons, durations per session
% =====================================================================

clearvars;
eeglab_path = '/usr/local/MATLAB/R2024b/toolbox/eeglab/eeglab2024.2';
addpath(eeglab_path);
addpath(fullfile(fileparts(mfilename('fullpath')), 'utils'));
eeglab nogui;

% ---- paths ----
OutputBase  = '/data2/2104/source_data/outputs/RAT_preprocessing/run_20261123_ica1hz';  % new preprocessing (flagged, not cut); old run: run_20260810
ALLOC_XLSX  = '/data2/2104/AnalysisScripts/Allocations.xlsx';
RESULTS_DIR = fullfile(OutputBase, 'features');
if ~exist(RESULTS_DIR, 'dir'), mkdir(RESULTS_DIR); end

% ---- event codes (task's RATtrialstructure.m) ----
C.FIXSTART = 200; C.FIXEND = 201; C.IDEA = 202; C.SPEAK = 203; C.RATE = 204;

% ---- window parameters ----
P.STIM_SKIP_S   = 0.5;   % skip visual evoked response after prompt onset
P.SPEECH_PREP_S = 0.5;   % trim pre-articulatory preparation before keypress
P.MIN_WIN_S     = 1.0;   % = Welch window, so resolution is always 1 Hz
P.TIME_LIMIT_S  = 30;    % RAT response deadline (design.trialdeadline in RATtask.m):
                         % timeout epochs end at prompt + 30 s (words stay on screen
                         % for 2 more s before the rating, not analysed)
P.N_TEST        = 30;    % test trials per session; the 5 practice trials use the
                         % same codes and come first, so the last 30 prompts = test
P.FIX_SKIP_S    = 0.5;   % skip the fixation-cross onset response (fixation = 4-5 s)
P.MAX_TRIAL_S   = 120;   % guard only: epochs longer than this indicate a missing
                         % end-of-trial marker (set above the RAT time limit)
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

% ---- sessions to skip entirely (unreadable / misfiled files only) ----
% Data-quality exclusions are applied in EEG_stats.Rmd, not here.
% Previous hand list: {16,'ses-1'; 16,'ses-2'; 21,'ses-2'; 19,'ses-2'; 60,'ses-0'}
EXCLUDE = cell(0, 2);
% individual recordings to skip (file name of the PostICA set)
EXCLUDE_FILES = { ...
    'PostICA_sub-21040075_ses-0_sub-21040075-ses-0-RAT.set' ...  % aborted first attempt (22 prompts);
    };                                                           % RAT-2 is the complete baseline run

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
allWins   = {'fix','think_all','think_resp','preresp'};

% ---- quick test mode: process only these subject numbers ([] = all) ----
ONLY_SUBJECTS = [];      % e.g. [5 10] for a first check before the full batch

rowsBand = {}; rowsChan = {}; rowsLZ = {}; rowsSpec = {}; rowsTrial = {}; rowsInfo = {};

sets = dir(fullfile(OutputBase, '**', 'PostICA_*.set'));
fprintf('Found %d PostICA sets.\n', numel(sets));

for i = 1:numel(sets)
    setFolder = sets(i).folder; setName = sets(i).name;
    [sesPath, sessionName] = fileparts(setFolder);
    [~, subjectID] = fileparts(sesPath);
    subjNum = mod(str2double(regexp(subjectID,'\d+','match','once')), 10000);
    if ~isempty(ONLY_SUBJECTS) && ~ismember(subjNum, ONLY_SUBJECTS), continue; end
    if any(strcmp(setName, EXCLUDE_FILES))
        fprintf('  [skip file] %s\n', setName); continue;
    end
    if ~isempty(EXCLUDE) && any(cellfun(@(n,s) n==subjNum && strcmp(s,sessionName), EXCLUDE(:,1), EXCLUDE(:,2)))
        fprintf('  [skip] %s / %s\n', subjectID, sessionName); continue;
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
        X = EEG.data(chans, :);

        E = eeg_event_codes(EEG, C.IDEA);
        E.bad = bad_intervals(EEG, E);      % boundary cuts + flagged-bad stretches
        W = rat_trial_windows(E, fs, C, P);

        roiIdx = cell(1, numel(ROIS));
        for r = 1:numel(ROIS)
            if isempty(ROIS(r).chans), roiIdx{r} = 1:numel(chans);
            else, roiIdx{r} = find(ismember(lower(labels), lower(string(ROIS(r).chans))));
            end
            if numel(roiIdx{r}) < numel(ROIS(r).chans)
                warning('  ROI %s: found %d of %d channels -- check channel names', ...
                    ROIS(r).name, numel(roiIdx{r}), numel(ROIS(r).chans));
            end
        end

        % ---- trial sets (indices into W)
        okThink = strcmp({W.think_status}, 'ok');
        resp    = [W.responded];
        idx.think_all  = find(okThink);
        idx.think_resp = find(okThink & resp);
        idx.preresp    = find(arrayfun(@(w) ~isnan(w.preresp(1)), W));
        idx.fix        = find(arrayfun(@(w) ~isempty(w.fix), W));

        % ---- trial spectra: trials x chan x freq (linear power)
        S = struct();
        S.think_all.psd  = piece_spectra(X, {W(idx.think_all).think_pieces}, fs, WELCH_WIN_S, WELCH_OVLP, FGRID);
        S.think_resp.psd = S.think_all.psd(ismember(idx.think_all, idx.think_resp), :, :);
        S.preresp.psd    = piece_spectra(X, arrayfun(@(w) w.preresp, W(idx.preresp), 'UniformOutput', false), fs, WELCH_WIN_S, WELCH_OVLP, FGRID);
        S.fix.psd        = piece_spectra(X, {W(idx.fix).fix}, fs, WELCH_WIN_S, WELCH_OVLP, FGRID);

        if isempty(idx.fix)
            warning('  no usable fixation windows -- relative power will be NaN');
            fixMean = nan(numel(chans), numel(FGRID));
        else
            fixMean = reshape(mean(S.fix.psd, 1, 'omitnan'), numel(chans), numel(FGRID));
        end

        % ---- session-level band power and ROI spectra per window
        for wc = allWins
            wt = wc{1};
            nT = numel(idx.(wt));
            if nT == 0, continue; end
            M = reshape(mean(S.(wt).psd, 1, 'omitnan'), numel(chans), numel(FGRID));
            for b = 1:numel(bandNames)
                fb = FGRID >= BANDS{b,2}(1) & FGRID < BANDS{b,2}(2);
                absCh = mean(M(:,fb), 2);
                fixCh = mean(fixMean(:,fb), 2);
                for c = 1:numel(chans)
                    rowsChan(end+1,:) = {subjectID, subjNum, sessionName, thisCond, string(wt), ...
                        labels(c), bandNames(b), 10*log10(absCh(c)), 10*log10(absCh(c)/fixCh(c)), nT}; %#ok<SAGROW>
                end
                for r = 1:numel(ROIS)
                    ci = roiIdx{r}; if isempty(ci), continue; end
                    a = mean(absCh(ci)); f0 = mean(fixCh(ci));
                    rowsBand(end+1,:) = {subjectID, subjNum, sessionName, thisCond, string(wt), ...
                        string(ROIS(r).name), bandNames(b), 10*log10(a), 10*log10(a/f0), nT, numel(ci)}; %#ok<SAGROW>
                end
            end
            for r = 1:numel(ROIS)
                ci = roiIdx{r}; if isempty(ci), continue; end
                spec = mean(M(ci,:), 1);
                for k = 1:numel(FGRID)
                    rowsSpec(end+1,:) = {subjectID, subjNum, sessionName, thisCond, string(wt), ...
                        string(ROIS(r).name), FGRID(k), spec(k), nT}; %#ok<SAGROW>
                end
            end
        end

        % ---- trial-level features + LZc (thinking epochs, all usable trials)
        segLen = round(LZ_SEG_S * fs);
        nAll = numel(idx.think_all);
        lzTrial = nan(nAll, numel(ROIS)); nSegTrial = zeros(nAll, 1);
        for t = 1:nAll
            w = W(idx.think_all(t));
            chLZ = [];
            for pc = 1:size(w.think_pieces, 1)
                p0 = w.think_pieces(pc,1); p1 = w.think_pieces(pc,2);
                for sg = 1:floor((p1 - p0 + 1) / segLen)
                    a0 = p0 + (sg-1)*segLen;
                    seg = double(X(:, a0:a0+segLen-1));
                    v = zeros(numel(chans), 1);
                    for c = 1:numel(chans), v(c) = lzc_normalized(seg(c,:), LZ_NSHUF); end
                    chLZ(:, end+1) = v; %#ok<AGROW>
                end
            end
            nSegTrial(t) = size(chLZ, 2);
            if nSegTrial(t) > 0
                chMean = mean(chLZ, 2);
                for r = 1:numel(ROIS)
                    if ~isempty(roiIdx{r}), lzTrial(t, r) = mean(chMean(roiIdx{r})); end
                end
            end
            Pt = reshape(S.think_all.psd(t,:,:), numel(chans), numel(FGRID));
            for r = 1:numel(ROIS)
                ci = roiIdx{r}; if isempty(ci), continue; end
                bp = nan(1, numel(bandNames));
                for b = 1:numel(bandNames)
                    fb = FGRID >= BANDS{b,2}(1) & FGRID < BANDS{b,2}(2);
                    bp(b) = 10*log10(mean(mean(Pt(ci,fb), 2)));
                end
                rowsTrial(end+1,:) = [{subjectID, subjNum, sessionName, thisCond, ...
                    w.test_trial, w.responded, w.rt_s, w.think_s, size(w.think_pieces,1), string(ROIS(r).name)}, ...
                    num2cell(bp), {lzTrial(t, r), nSegTrial(t)}]; %#ok<SAGROW>
            end
        end
        % session LZc: segment-weighted mean over trials, for both trial sets
        isResp = ismember(idx.think_all, idx.think_resp)';
        for wc = {'think_all', 'think_resp'}
            sel = true(nAll, 1); if strcmp(wc{1}, 'think_resp'), sel = isResp; end
            wts = nSegTrial .* sel;
            if sum(wts) == 0, continue; end
            for r = 1:numel(ROIS)
                ok = wts > 0 & ~isnan(lzTrial(:, r));
                if ~any(ok), continue; end
                rowsLZ(end+1,:) = {subjectID, subjNum, sessionName, thisCond, string(wc{1}), ...
                    string(ROIS(r).name), sum(lzTrial(ok, r) .* wts(ok)) / sum(wts(ok)), sum(wts)}; %#ok<SAGROW>
            end
        end

        st = {W.think_status};
        thinkS = [W(idx.think_all).think_s];
        isPrac = [W.practice];
        okRT = ~isPrac & strcmp(st, 'ok');
        rowsInfo(end+1,:) = {subjectID, subjNum, sessionName, thisCond, E.nTrialsOrig, ...
            max(0, E.nTrialsOrig - P.N_TEST), sum(~isPrac), sum(resp & ~isPrac), ...
            numel(idx.think_all), numel(idx.think_resp), numel(idx.preresp), numel(idx.fix), ...
            mean(thinkS), sum(thinkS), median([W(okRT).rt_s], 'omitnan'), max([W(okRT).rt_s]), ...
            P.N_TEST - sum(~isPrac), sum(strcmp(st,'response_lost')), sum(strcmp(st,'bad_timing')), ...
            sum(strcmp(st,'too_short')), sum(strcmp(st,'fragmented')), ...
            sum(arrayfun(@(w) size(w.think_pieces,1) > 1, W)), ...
            sum(nSegTrial), E.haveUr, string(setName)}; %#ok<SAGROW>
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
writetable(cell2table(rowsLZ, 'VariableNames', [id, {'window','roi','lzc','n_segments'}]), ...
    fullfile(RESULTS_DIR, 'eeg_session_lzc.csv'));
writetable(cell2table(rowsSpec, 'VariableNames', [id, {'window','roi','freq','power','n_trials'}]), ...
    fullfile(RESULTS_DIR, 'eeg_roi_spectra.csv'));
writetable(cell2table(rowsTrial, 'VariableNames', [id, {'test_trial','responded','rt_s','think_s','n_pieces','roi'}, ...
    cellstr("think_" + bandNames + "_dB"), {'lzc','n_lz_segments'}]), ...
    fullfile(RESULTS_DIR, 'eeg_trial_features.csv'));
writetable(cell2table(rowsInfo, 'VariableNames', [id, {'n_prompts_recorded','n_practice', ...
    'n_test_surviving','n_responded','n_think_all','n_think_resp', ...
    'n_preresp','n_fix','mean_think_s','total_think_s','median_rt_s','max_rt_s', ...
    'drop_onset_removed','drop_response_lost','drop_bad_timing','drop_too_short','drop_fragmented', ...
    'n_split_trials','n_lz_segments','urevent_ok','file'}]), ...
    fullfile(RESULTS_DIR, 'eeg_session_info.csv'));
fprintf('\nFeatures written to %s\nNext: python fit_aperiodic.py, then EEG_stats.Rmd\n', RESULTS_DIR);


% =====================================================================
function P = piece_spectra(data, pieces, fs, winS, ovlp, fgrid)
% PSD per trial on fgrid (linear power): trials x chans x freqs.
% pieces{t} is a k x 2 matrix of [start end] samples; a trial's spectrum is the
% length-weighted mean of its pieces' Welch spectra.
nT = numel(pieces); nC = size(data, 1);
P = nan(nT, nC, numel(fgrid));
for t = 1:nT
    pc = pieces{t};
    acc = zeros(nC, numel(fgrid)); wsum = 0;
    for k = 1:size(pc, 1)
        seg = data(:, pc(k,1):pc(k,2));
        len = size(seg, 2);
        for c = 1:nC
            [pxx, f] = local_welch(seg(c,:), fs, winS, ovlp);
            acc(c,:) = acc(c,:) + len * interp1(f, pxx, fgrid, 'linear', NaN);
        end
        wsum = wsum + len;
    end
    if wsum > 0, P(t,:,:) = reshape(acc / wsum, 1, nC, numel(fgrid)); end
end
end
