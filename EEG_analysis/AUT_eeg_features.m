% =====================================================================
% AUT_eeg_features.m
% ---------------------------------------------------------------------
% EEG features from the cleaned AUT recordings (PostICA_*.set written by
% RAT_preprocessing.m with EEG_TASK=AUT). Counterpart of RAT_eeg_features.m;
% statistics are done in R.
%
% Windows (utils/aut_item_windows.m), test items only (the first of 4 items
% is the practice item):
%   fix    : pre-item fixation, 100 + 0.5 s -> 101 (task baseline)
%   word   : object word on screen, 101 + 0.5 s -> first 102
%   think  : silent idea generation, one window per 102 -> 103 gap of >= 1 s
%            (shorter gaps are speech continuations: the task stops every voice
%            recording after ~1.06 s), [102 + 1 s, 103 - 0.5 s], or the last
%            102 -> end of the item. Each think window is linked to the response
%            it precedes (resp_no within the item).
%   speech : speech periods (EEG.etc.speech_regions from preprocessing) within
%            test items -- used only to check muscle contamination: gamma power
%            over temporal sites should be much higher in speech than in think.
% All windows skip flagged artefact (EEG.etc.bad_sample_mask) and, for non-speech
% windows, the speech periods; pieces >= 1 s are kept.
%
% Features: absolute and fixation-relative band power per ROI and channel,
% Lempel-Ziv complexity in 2-s segments of the think windows (Schartner et al.
% 2017), ROI spectra for aperiodic fitting (fit_aperiodic.py), and an
% interval-level table (one row per think window x ROI) for joining with the
% coded AUT responses.
%
% Outputs (RESULTS_DIR): aut_session_bandpower.csv, aut_channel_bandpower.csv,
% aut_session_lzc.csv, aut_roi_spectra.csv, aut_interval_features.csv,
% aut_session_info.csv
% Run on the server:  matlab -nodisplay -batch "AUT_eeg_features"
% Quick test:         EEG_ONLY_SUBJECTS="10" matlab -nodisplay -batch "AUT_eeg_features"
% =====================================================================

clearvars;
eeglab_path = '/usr/local/MATLAB/R2024b/toolbox/eeglab/eeglab2024.2';
addpath(eeglab_path);
addpath(fullfile(fileparts(mfilename('fullpath')), 'utils'));
eeglab nogui;

% ---- paths ----
OutputRoot = strtrim(getenv('EEG_OUTPUT_ROOT'));
if isempty(OutputRoot), OutputRoot = '/data2/2104/source_data/outputs'; end
OutputBase  = fullfile(OutputRoot, 'AUT_preprocessing', 'run_20261124_ica1hz');
ALLOC_XLSX  = '/data2/2104/AnalysisScripts/Allocations.xlsx';
RESULTS_DIR = fullfile(OutputBase, 'features');
if ~exist(RESULTS_DIR, 'dir'), mkdir(RESULTS_DIR); end

% ---- event codes (AUT/AUTTrialstructure.m) ----
C = struct('FIXSTART', 100, 'WORD', 101, 'IDEA', 102, 'SPEAK', 103);

% ---- window parameters ----
P.N_TEST       = 3;     % test items per session (preceded by 1 practice item)
P.FIX_SKIP_S   = 0.5;   % skip the fixation-onset response
P.STIM_SKIP_S  = 0.5;   % skip the visual response to the object word
P.MERGE_S      = 1.0;   % 102 -> 103 gaps shorter than this = speech continuation
P.SKIP_AFTER_S = 1.0;   % speech may run on ~1 s after 102
P.PRE_SPEECH_S = 0.5;   % articulation starts before the voice key fires
P.MIN_WIN_S    = 1.0;   % = Welch window (1-Hz resolution)
P.ITEM_MAX_S   = 180;   % task deadline per item (non-recording time)

% ---- spectral parameters (as for the RAT) ----
WELCH_WIN_S = 1.0; WELCH_OVLP = 0.5;
FGRID = 1:45;
BANDS = { 'delta',[1 4]; 'theta',[4 8]; 'alpha',[8 13]; 'beta',[13 30]; 'gamma',[30 45] };

% ---- ROIs (BioSemi 64) ----
ROIS = struct( ...
  'name',  {'FM', 'POST', 'RTEMP', 'TEMP', 'ALL'}, ...
  'chans', {{'Fz','FCz','Cz'}, ...
            {'Pz','POz','Oz','P3','P4','PO3','PO4','O1','O2'}, ...
            {'T8','TP8','FT8','C6','CP6'}, ...
            {'T7','T8','TP7','TP8','FT7','FT8'}, ...   % bilateral temporal: muscle check
            {}});

% ---- recordings to skip (fragments; the session's complete file is used) ----
EXCLUDE_FILES = {'sub-21040012_ses0_AUT2', 'sub-21040012_ses0_AUT.', 'sub-21040075-ses-0-AUT-2'};

% ---- Lempel-Ziv ----
LZ_SEG_S = 2.0;  LZ_NSHUF = 3;  rng(2104);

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
allWins   = {'fix','word','think','speech'};

ONLY_SUBJECTS = [];
envSubs = strtrim(getenv('EEG_ONLY_SUBJECTS'));
if ~isempty(envSubs), ONLY_SUBJECTS = str2num(envSubs); end %#ok<ST2NM>

rowsBand = {}; rowsChan = {}; rowsLZ = {}; rowsSpec = {}; rowsInt = {}; rowsInfo = {};

sets = dir(fullfile(OutputBase, '**', 'PostICA_*.set'));
fprintf('Found %d PostICA sets in %s\n', numel(sets), OutputBase);

for i = 1:numel(sets)
    setFolder = sets(i).folder; setName = sets(i).name;
    [sesPath, sessionName] = fileparts(setFolder);
    [~, subjectID] = fileparts(sesPath);
    subjNum = mod(str2double(regexp(subjectID,'\d+','match','once')), 10000);
    if ~isempty(ONLY_SUBJECTS) && ~ismember(subjNum, ONLY_SUBJECTS), continue; end
    if any(contains(setName, EXCLUDE_FILES)), fprintf('  [skip file] %s\n', setName); continue; end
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

        % events in time order (bad stretches are flagged, not cut, so all survive)
        E = eeg_event_codes(EEG, C.IDEA);
        bad = bad_intervals(EEG, E);
        keep = ~isnan(E.codes) & ~E.isBoundary;
        [lats, ord] = sort(E.lats(keep)); codesAll = E.codes(keep); codesAll = codesAll(ord);
        speech = zeros(0, 2);
        if isfield(EEG.etc, 'speech_regions'), speech = round(EEG.etc.speech_regions); end
        [W, info] = aut_item_windows(codesAll, lats, fs, C, P, bad, speech);

        % speech windows inside test items (muscle check), excluding flagged data
        itemFix = lats(codesAll == C.FIXSTART);
        testStart = itemFix(max(1, numel(itemFix) - P.N_TEST + 1));
        spW = {};
        for r = 1:size(speech, 1)
            if speech(r,1) < testStart, continue; end
            pc = split_bad(speech(r,1), speech(r,2), bad, round(P.MIN_WIN_S * fs));
            if ~isempty(pc), spW{end+1} = pc; end %#ok<AGROW>
        end

        roiIdx = cell(1, numel(ROIS));
        for r = 1:numel(ROIS)
            if isempty(ROIS(r).chans), roiIdx{r} = 1:numel(chans);
            else, roiIdx{r} = find(ismember(lower(labels), lower(string(ROIS(r).chans))));
            end
        end

        kinds = {W.kind};
        idx.fix   = find(strcmp(kinds, 'fix'));
        idx.word  = find(strcmp(kinds, 'word'));
        idx.think = find(strcmp(kinds, 'think'));
        S = struct();
        for wc = {'fix', 'word', 'think'}
            S.(wc{1}).psd = piece_spectra(X, {W(idx.(wc{1})).pieces}, fs, WELCH_WIN_S, WELCH_OVLP, FGRID);
            S.(wc{1}).dur = [W(idx.(wc{1})).dur_s];
        end
        S.speech.psd = piece_spectra(X, spW, fs, WELCH_WIN_S, WELCH_OVLP, FGRID);
        S.speech.dur = cellfun(@(p) sum(p(:,2) - p(:,1) + 1) / fs, spW);

        if isempty(idx.fix)
            fixMean = nan(numel(chans), numel(FGRID));
        else
            fixMean = wmean(S.fix.psd, S.fix.dur, numel(chans), numel(FGRID));
        end

        % ---- session-level band power and ROI spectra per window (duration-weighted)
        for wc = allWins
            wt = wc{1};
            nT = size(S.(wt).psd, 1);
            if nT == 0, continue; end
            M = wmean(S.(wt).psd, S.(wt).dur, numel(chans), numel(FGRID));
            for b = 1:numel(bandNames)
                fb = FGRID >= BANDS{b,2}(1) & FGRID < BANDS{b,2}(2);
                absCh = mean(M(:,fb), 2); fixCh = mean(fixMean(:,fb), 2);
                for c = 1:numel(chans)
                    rowsChan(end+1,:) = {subjectID, subjNum, sessionName, thisCond, string(wt), ...
                        labels(c), bandNames(b), 10*log10(absCh(c)), 10*log10(absCh(c)/fixCh(c)), nT}; %#ok<SAGROW>
                end
                for r = 1:numel(ROIS)
                    ci = roiIdx{r}; if isempty(ci), continue; end
                    a = mean(absCh(ci)); f0 = mean(fixCh(ci));
                    rowsBand(end+1,:) = {subjectID, subjNum, sessionName, thisCond, string(wt), ...
                        string(ROIS(r).name), bandNames(b), 10*log10(a), 10*log10(a/f0), nT, ...
                        sum(S.(wt).dur), numel(ci)}; %#ok<SAGROW>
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

        % ---- interval-level features + LZc (think windows)
        segLen = round(LZ_SEG_S * fs);
        nInt = numel(idx.think);
        lzInt = nan(nInt, numel(ROIS)); nSeg = zeros(nInt, 1);
        for t = 1:nInt
            w = W(idx.think(t));
            chLZ = [];
            for pc = 1:size(w.pieces, 1)
                p0 = w.pieces(pc,1); p1 = w.pieces(pc,2);
                for sg = 1:floor((p1 - p0 + 1) / segLen)
                    a0 = p0 + (sg-1)*segLen;
                    seg = double(X(:, a0:a0+segLen-1));
                    v = zeros(numel(chans), 1);
                    for c = 1:numel(chans), v(c) = lzc_normalized(seg(c,:), LZ_NSHUF); end
                    chLZ(:, end+1) = v; %#ok<AGROW>
                end
            end
            nSeg(t) = size(chLZ, 2);
            if nSeg(t) > 0
                chMean = mean(chLZ, 2);
                for r = 1:numel(ROIS)
                    if ~isempty(roiIdx{r}), lzInt(t, r) = mean(chMean(roiIdx{r})); end
                end
            end
            Pt = reshape(S.think.psd(t,:,:), numel(chans), numel(FGRID));
            for r = 1:numel(ROIS)
                ci = roiIdx{r}; if isempty(ci), continue; end
                bp = nan(1, numel(bandNames)); bpr = nan(1, numel(bandNames));
                for b = 1:numel(bandNames)
                    fb = FGRID >= BANDS{b,2}(1) & FGRID < BANDS{b,2}(2);
                    bp(b)  = 10*log10(mean(mean(Pt(ci,fb), 2)));
                    bpr(b) = bp(b) - 10*log10(mean(mean(fixMean(ci,fb), 2)));
                end
                rowsInt(end+1,:) = [{subjectID, subjNum, sessionName, thisCond, w.item_test, w.resp_no, ...
                    w.gap_s, w.dur_s, w.t_on_task_s, size(w.pieces,1), string(ROIS(r).name)}, ...
                    num2cell(bp), num2cell(bpr), {lzInt(t, r), nSeg(t)}]; %#ok<SAGROW>
            end
        end
        if sum(nSeg) > 0
            for r = 1:numel(ROIS)
                ok = nSeg > 0 & ~isnan(lzInt(:, r));
                if ~any(ok), continue; end
                rowsLZ(end+1,:) = {subjectID, subjNum, sessionName, thisCond, "think", ...
                    string(ROIS(r).name), sum(lzInt(ok, r) .* nSeg(ok)) / sum(nSeg(ok)), sum(nSeg)}; %#ok<SAGROW>
            end
        end

        rowsInfo(end+1,:) = {subjectID, subjNum, sessionName, thisCond, info.n_items, info.n_test_items, ...
            info.n_102, info.n_103, info.n_utterances, info.n_gaps_merged, ...
            nInt, sum(S.think.dur), numel(idx.fix), sum(S.fix.dur), sum(S.word.dur), ...
            numel(spW), sum(S.speech.dur), sum(nSeg), ...
            100 * mean(EEG.etc.bad_sample_mask), string(setName)}; %#ok<SAGROW>
    catch err
        warning('  failed on %s (%s)', setName, err.message);
    end
end

% ---- write tables ----
id = {'subject','subjNum','session','condition'};
writetable(cell2table(rowsBand, 'VariableNames', [id, {'window','roi','band','power_dB','rel_fix_dB','n_windows','total_s','n_chans'}]), ...
    fullfile(RESULTS_DIR, 'aut_session_bandpower.csv'));
writetable(cell2table(rowsChan, 'VariableNames', [id, {'window','channel','band','power_dB','rel_fix_dB','n_windows'}]), ...
    fullfile(RESULTS_DIR, 'aut_channel_bandpower.csv'));
writetable(cell2table(rowsLZ, 'VariableNames', [id, {'window','roi','lzc','n_segments'}]), ...
    fullfile(RESULTS_DIR, 'aut_session_lzc.csv'));
writetable(cell2table(rowsSpec, 'VariableNames', [id, {'window','roi','freq','power','n_windows'}]), ...
    fullfile(RESULTS_DIR, 'aut_roi_spectra.csv'));
writetable(cell2table(rowsInt, 'VariableNames', [id, {'item','resp_no','gap_s','think_s','t_on_task_s','n_pieces','roi'}, ...
    cellstr(bandNames + "_dB"), cellstr(bandNames + "_rel_fix_dB"), {'lzc','n_lz_segments'}]), ...
    fullfile(RESULTS_DIR, 'aut_interval_features.csv'));
writetable(cell2table(rowsInfo, 'VariableNames', [id, {'n_items','n_test_items','n_102','n_103', ...
    'n_utterances','n_gaps_merged','n_think','think_s','n_fix','fix_s','word_s','n_speech','speech_s', ...
    'n_lz_segments','pct_flagged','file'}]), ...
    fullfile(RESULTS_DIR, 'aut_session_info.csv'));
fprintf('\nAUT features written to %s\n', RESULTS_DIR);


% =====================================================================
function M = wmean(psd, dur, nC, nF)
% duration-weighted mean over windows of a windows x chans x freqs array
wts = dur(:) / sum(dur);
M = reshape(sum(psd .* wts, 1, 'omitnan'), nC, nF);
end

function P = piece_spectra(data, pieces, fs, winS, ovlp, fgrid)
% PSD per window on fgrid (linear power): windows x chans x freqs; a window's
% spectrum is the length-weighted mean of its pieces' Welch spectra.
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

function pcs = split_bad(a, b, bad, minLen)
% pieces of [a, b] avoiding the bad intervals, each >= minLen samples
pcs = zeros(0, 2); cur = a;
for k = find(bad(:,1) <= b & bad(:,2) >= a)'
    if bad(k,1) - 1 - cur >= minLen, pcs(end+1,:) = [cur, bad(k,1) - 1]; end %#ok<AGROW>
    cur = max(cur, bad(k,2) + 1);
end
if b - cur >= minLen, pcs(end+1,:) = [cur, b]; end
end
