% =====================================================================
% RAT_eeg_features.m
% ---------------------------------------------------------------------
% EEG features from the preprocessed RAT recordings (PostICA_*.set from
% EEG_preprocessing.m with EEG_TASK=RAT). Statistics are in EEG_stats.Rmd.
%
% Windows (utils/rat_trial_windows.m), test trials only (the 5 practice
% trials that precede the 30 test trials are skipped):
%   think_all  : thinking epoch of every test trial, prompt + 0.5 s ->
%                keypress - 0.5 s (responded) or prompt + 30 s (time-out)
%   think_resp : the same epochs, responded trials only
%   preresp    : last 2 s before keypress - 0.5 s (responded trials)
%   fix        : pre-trial fixation, 200 + 0.5 s -> 201 (fixation lasts 4-5 s)
% Flagged artefact (EEG.etc.bad_sample_mask) is cut out of every window and
% the remaining pieces of at least 1 s (= the Welch window) are used. Trials
% are numbered from the original event list (EEG.urevent).
%
% Features: band power (Welch, 1-s Hann windows, 50% overlap, 1-45 Hz) per
% channel and ROI, absolute and relative to fixation (dB); Lempel-Ziv
% complexity in 2-s segments (utils/lzc_normalized.m); ROI spectra for the
% aperiodic fits (fit_aperiodic.py); a trial-level table.
% ROIs: FM = Fz FCz Cz; POST = Pz POz Oz P3 P4 PO3 PO4 O1 O2;
%       RTEMP = T8 TP8 FT8 C6 CP6; ALL = all 64 channels.
% Session exclusions are applied in EEG_stats.Rmd, not here.
%
% Outputs (<run folder>/features/):
%   eeg_session_bandpower.csv  subject x session x window x ROI x band
%   eeg_channel_bandpower.csv  same per channel
%   eeg_session_lzc.csv        subject x session x window x ROI
%   eeg_roi_spectra.csv        subject x session x window x ROI x frequency
%   eeg_trial_features.csv     subject x session x trial x ROI (thinking epoch)
%   eeg_session_info.csv       trial counts, drop reasons and durations
%
% Usage (paths from eeg_config.m):
%   matlab -nodisplay -batch "RAT_eeg_features"
%   EEG_ONLY_SUBJECTS="5 10" matlab -nodisplay -batch "RAT_eeg_features"
% =====================================================================

clearvars;
scriptDir = fileparts(mfilename('fullpath'));
addpath(scriptDir, fullfile(scriptDir, 'utils'));
cfg = eeg_config({'eeglab_path', 'alloc_xlsx', 'output_root'});
addpath(cfg.eeglab_path);
eeglab nogui;

OutputBase  = fullfile(cfg.output_root, 'RAT_preprocessing', cfg.run_name.RAT);
RESULTS_DIR = fullfile(OutputBase, 'features');
if ~exist(RESULTS_DIR, 'dir'), mkdir(RESULTS_DIR); end

% ---- event codes (RATgame/RATtrialstructure.m) ----
C.FIXSTART = 200; C.FIXEND = 201; C.IDEA = 202; C.SPEAK = 203; C.RATE = 204;

% ---- window parameters ----
P.STIM_SKIP_S   = 0.5;   % skip visual evoked response after prompt onset
P.SPEECH_PREP_S = 0.5;   % trim pre-articulatory preparation before keypress
P.MIN_WIN_S     = 1.0;   % = Welch window, so resolution is always 1 Hz
P.TIME_LIMIT_S  = 30;    % response deadline (design.trialdeadline in RATtask.m)
P.N_TEST        = 30;    % test trials per session (the last 30 prompts)
P.FIX_SKIP_S    = 0.5;   % skip the fixation-cross onset response (fixation = 4-5 s)
P.PRERESP_S     = 2.0;   % response-locked window length
P.MIN_FIX_S     = 1.0;   % minimum fixation piece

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

% ---- allocation (EEG folder ses-0/1/2 = task session 1/2/3) ----
A = read_allocation(cfg.alloc_xlsx);

bandNames = string(BANDS(:,1))';
allWins   = {'fix','think_all','think_resp','preresp'};

ONLY_SUBJECTS = [];
envSubs = strtrim(getenv('EEG_ONLY_SUBJECTS'));
if ~isempty(envSubs), ONLY_SUBJECTS = str2num(envSubs); end %#ok<ST2NM>

rowsBand = {}; rowsChan = {}; rowsLZ = {}; rowsSpec = {}; rowsTrial = {}; rowsInfo = {};

sets = dir(fullfile(OutputBase, '**', 'PostICA_*.set'));
fprintf('Found %d PostICA sets.\n', numel(sets));

for i = 1:numel(sets)
    setFolder = sets(i).folder; setName = sets(i).name;
    [sesPath, sessionName] = fileparts(setFolder);
    [~, subjectID] = fileparts(sesPath);
    subjNum = mod(str2double(regexp(subjectID,'\d+','match','once')), 10000);
    if ~isempty(ONLY_SUBJECTS) && ~ismember(subjNum, ONLY_SUBJECTS), continue; end
    if is_excluded_set(setName, 'RAT')
        fprintf('  [skip file] %s\n', setName); continue;
    end
    allocSessNum = str2double(regexp(sessionName,'\d+','match','once')) + 1;
    aRow = find(A.pid==subjNum & A.session==allocSessNum, 1);
    if isempty(aRow), fprintf('  [no alloc] %s / %s\n', subjectID, sessionName); continue; end
    thisCond = A.cond(aRow);
    fprintf('  [%2d/%2d] %s / %s -> %s\n', i, numel(sets), subjectID, sessionName, thisCond);

    try
        EEG = pop_loadset('filename', setName, 'filepath', setFolder);
        fs = EEG.srate;
        chans = 1:min(64, EEG.nbchan);
        labels = string({EEG.chanlocs(chans).labels});
        X = EEG.data(chans, :);

        E = eeg_event_codes(EEG, C.IDEA);
        E.bad = bad_intervals(EEG, E);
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

        % ---- windows per set (indices into W)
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
        nAll = numel(idx.think_all);
        [lzTrial, nSegTrial] = lz_session(X, {W(idx.think_all).think_pieces}, ...
                                          round(LZ_SEG_S * fs), roiIdx, LZ_NSHUF);
        for t = 1:nAll
            w = W(idx.think_all(t));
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
