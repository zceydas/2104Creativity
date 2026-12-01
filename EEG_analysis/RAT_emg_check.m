% RAT_emg_check.m
% =====================================================================
% Checks whether the psilocybin effects on high-frequency EEG during the
% Remote Associates Test reflect scalp-muscle (EMG) activity. Same sets,
% windows and session conditions as RAT_eeg_features.m.
%
% For each PostICA set:
%   1. Spectra up to 200 Hz (thinking epochs of all trials, fixation), per
%      ROI, including frontopolar and left/right temporal ROIs. EMG has a
%      broad spectrum that stays high well above 45 Hz; neural gamma falls
%      off with frequency.
%   2. Channel band power in 30-45 Hz and in two line-noise-free high bands
%      (70-110 and 130-170 Hz).
%   3. Lempel-Ziv complexity (thinking epochs, all trials) recomputed after
%      low-pass filtering (default 30 and 45 Hz), so that it cannot be driven
%      by high-frequency muscle activity.
%   4. Residual muscle components: ICLabel muscle probabilities of the
%      independent components that were kept (below the 0.8 removal threshold).
%
% Outputs (in <output_root>/RAT_preprocessing/<run>/features_emg/):
%   emg_roi_spectra.csv     subject x session x window x ROI x frequency (1-200 Hz)
%   emg_channel_power.csv   subject x session x window x channel x band
%   emg_lzc_lowpass.csv     subject x session x ROI x low-pass cutoff
%   emg_ic_residual.csv     subject x session: kept components and muscle probability
%
% Usage (paths from eeg_config.m):
%   matlab -nodisplay -batch "RAT_emg_check"
%   EMG_LZ_CUTOFFS="30" EEG_ONLY_SUBJECTS="5 10" matlab -nodisplay -batch "RAT_emg_check"
% =====================================================================

clearvars;
scriptDir = fileparts(mfilename('fullpath'));
addpath(scriptDir, fullfile(scriptDir, 'utils'));
cfg = eeg_config({'eeglab_path', 'alloc_xlsx', 'output_root'});
addpath(cfg.eeglab_path);
eeglab nogui;

OutputBase  = fullfile(cfg.output_root, 'RAT_preprocessing', cfg.run_name.RAT);
RESULTS_DIR = fullfile(OutputBase, 'features_emg');
if ~exist(RESULTS_DIR, 'dir'), mkdir(RESULTS_DIR); end

% ---- as in RAT_eeg_features.m ----
C.FIXSTART = 200; C.FIXEND = 201; C.IDEA = 202; C.SPEAK = 203; C.RATE = 204;
P.STIM_SKIP_S = 0.5; P.SPEECH_PREP_S = 0.5; P.MIN_WIN_S = 1.0; P.TIME_LIMIT_S = 30;
P.N_TEST = 30; P.FIX_SKIP_S = 0.5; P.PRERESP_S = 2.0; P.MIN_FIX_S = 1.0;
WELCH_WIN_S = 1.0; WELCH_OVLP = 0.5;
LZ_SEG_S = 2.0; LZ_NSHUF = 3; rng(2104);

FGRID = 1:200;                                   % Hz, 1-Hz bins (fs = 512 Hz)
BANDS = { 'gamma',[30 45]; 'hf70_110',[70 110]; 'hf130_170',[130 170] };   % avoid 60/120/180 Hz

ROIS = struct( ...
  'name',  {'FM', 'POST', 'RTEMP', 'LTEMP', 'FP', 'CENT', 'ALL'}, ...
  'chans', {{'Fz','FCz','Cz'}, ...
            {'Pz','POz','Oz','P3','P4','PO3','PO4','O1','O2'}, ...
            {'T8','TP8','FT8','C6','CP6'}, ...
            {'T7','TP7','FT7','C5','CP5'}, ...
            {'Fp1','Fpz','Fp2','AF7','AF8'}, ...
            {'Cz','C1','C2','CPz','CP1','CP2'}, ...
            {}});

lzCut = [30 45];
envCut = strtrim(getenv('EMG_LZ_CUTOFFS'));
if ~isempty(envCut), lzCut = str2num(envCut); end %#ok<ST2NM>

A = read_allocation(cfg.alloc_xlsx);
bandNames = string(BANDS(:,1))';
ONLY_SUBJECTS = [];
envSubs = strtrim(getenv('EEG_ONLY_SUBJECTS'));
if ~isempty(envSubs), ONLY_SUBJECTS = str2num(envSubs); end %#ok<ST2NM>

rowsSpec = {}; rowsChan = {}; rowsLZ = {}; rowsIC = {};
sets = dir(fullfile(OutputBase, '**', 'PostICA_*.set'));
fprintf('Found %d PostICA sets.\n', numel(sets));

for i = 1:numel(sets)
    setFolder = sets(i).folder; setName = sets(i).name;
    [sesPath, sessionName] = fileparts(setFolder);
    [~, subjectID] = fileparts(sesPath);
    subjNum = mod(str2double(regexp(subjectID,'\d+','match','once')), 10000);
    if ~isempty(ONLY_SUBJECTS) && ~ismember(subjNum, ONLY_SUBJECTS), continue; end
    if is_excluded_set(setName, 'RAT'), continue; end
    aRow = find(A.pid==subjNum & A.session==str2double(regexp(sessionName,'\d+','match','once')) + 1, 1);
    if isempty(aRow), continue; end
    thisCond = A.cond(aRow);
    fprintf('  [%2d/%2d] %s / %s -> %s\n', i, numel(sets), subjectID, sessionName, thisCond);
    id = {subjectID, subjNum, sessionName, thisCond, string(setName)};

    try
        EEG = pop_loadset('filename', setName, 'filepath', setFolder);
        fs = EEG.srate;
        chans = 1:min(64, EEG.nbchan);
        labels = string({EEG.chanlocs(chans).labels});
        X = EEG.data(chans, :);

        E = eeg_event_codes(EEG, C.IDEA);
        E.bad = bad_intervals(EEG, E);
        W = rat_trial_windows(E, fs, C, P);
        idx.think_all = find(strcmp({W.think_status}, 'ok'));
        idx.fix       = find(arrayfun(@(w) ~isempty(w.fix), W));

        roiIdx = cell(1, numel(ROIS));
        for r = 1:numel(ROIS)
            if isempty(ROIS(r).chans), roiIdx{r} = 1:numel(chans);
            else, roiIdx{r} = find(ismember(lower(labels), lower(string(ROIS(r).chans))));
            end
        end

        % ---- 1-2. spectra to 200 Hz and channel band power
        pieces.think_all = {W(idx.think_all).think_pieces};
        pieces.fix       = {W(idx.fix).fix};
        for wc = {'think_all', 'fix'}
            wt = wc{1};
            if isempty(pieces.(wt)), continue; end
            Ps = piece_spectra(X, pieces.(wt), fs, WELCH_WIN_S, WELCH_OVLP, FGRID);
            M = reshape(mean(Ps, 1, 'omitnan'), numel(chans), numel(FGRID));
            nT = size(Ps, 1);
            for r = 1:numel(ROIS)
                spec = mean(M(roiIdx{r}, :), 1);
                for k = 1:numel(FGRID)
                    rowsSpec(end+1,:) = [id, {string(wt), string(ROIS(r).name), FGRID(k), spec(k), nT}]; %#ok<SAGROW>
                end
            end
            for b = 1:numel(bandNames)
                fb = FGRID >= BANDS{b,2}(1) & FGRID < BANDS{b,2}(2);
                bp = mean(M(:, fb), 2);
                for c = 1:numel(chans)
                    rowsChan(end+1,:) = [id, {string(wt), labels(c), bandNames(b), 10*log10(bp(c)), nT}]; %#ok<SAGROW>
                end
            end
        end

        % ---- 3. LZc after low-pass filtering (continuous data, then the same pieces)
        for cut = lzCut
            EEGf = pop_eegfiltnew(EEG, 'hicutoff', cut);
            Xf = EEGf.data(chans, :);
            [lz, nSeg] = lz_session(Xf, pieces.think_all, round(LZ_SEG_S * fs), roiIdx, LZ_NSHUF);
            w = nSeg / max(sum(nSeg), 1);
            for r = 1:numel(ROIS)
                ok = nSeg > 0 & ~isnan(lz(:, r));
                rowsLZ(end+1,:) = [id, {string(ROIS(r).name), cut, ...
                    sum(lz(ok, r) .* w(ok)) / sum(w(ok)), sum(nSeg)}]; %#ok<SAGROW>
            end
            clear EEGf Xf
        end

        % ---- 4. kept components' ICLabel muscle probability
        nKept = NaN; nKeptMuscleMax = NaN; sumMuscleKept = NaN; maxMuscleKept = NaN;
        if isfield(EEG.etc, 'ic_classification') && isfield(EEG.etc.ic_classification.ICLabel, 'orig_classifications')
            cl = EEG.etc.ic_classification.ICLabel.orig_classifications;   % brain muscle eye heart line chan other
            kept = ~(cl(:,2) >= 0.8 | cl(:,3) >= 0.8 | cl(:,5) >= 0.8);    % removal rule of EEG_preprocessing.m
            [~, mx] = max(cl, [], 2);
            nKept = sum(kept); nKeptMuscleMax = sum(kept & mx == 2);
            sumMuscleKept = sum(cl(kept, 2)); maxMuscleKept = max([cl(kept, 2); 0]);
        end
        rowsIC(end+1,:) = [id, {nKept, nKeptMuscleMax, sumMuscleKept, maxMuscleKept}]; %#ok<SAGROW>
    catch err
        fprintf(2, '  ERROR %s: %s\n', setName, err.message);
    end
end

idCols = {'subject','subjNum','session','condition','file'};
writetable(cell2table(rowsSpec, 'VariableNames', [idCols, {'window','roi','freq','power','n_trials'}]), ...
    fullfile(RESULTS_DIR, 'emg_roi_spectra.csv'));
writetable(cell2table(rowsChan, 'VariableNames', [idCols, {'window','channel','band','power_dB','n_trials'}]), ...
    fullfile(RESULTS_DIR, 'emg_channel_power.csv'));
writetable(cell2table(rowsLZ, 'VariableNames', [idCols, {'roi','lowpass_hz','lzc','n_segments'}]), ...
    fullfile(RESULTS_DIR, 'emg_lzc_lowpass.csv'));
writetable(cell2table(rowsIC, 'VariableNames', [idCols, {'n_ic_kept','n_kept_muscle_max','sum_muscle_prob_kept','max_muscle_prob_kept'}]), ...
    fullfile(RESULTS_DIR, 'emg_ic_residual.csv'));
fprintf('Done: %s\n', RESULTS_DIR);
