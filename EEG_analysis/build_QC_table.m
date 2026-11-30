% =====================================================================
% build_QC_table.m
% ---------------------------------------------------------------------
% Rebuilds QC_summary.csv for a preprocessing run from the saved
% PostICA_*.set files (no reprocessing): channel rejection, flagged samples,
% ICLabel removals, speech markers and the residual line noise of the final
% data. Use it when QC rows were not written by the preprocessing run itself.
%
% Not recoverable from the final data (written as NaN): line60_raw_db, and
% line60_postICA_db for recordings that went through the step-7 line-noise
% cleanup.
%
% Usage (paths from eeg_config.m):
%   EEG_TASK=RAT matlab -nodisplay -batch "build_QC_table"
% Output: QC_summary_rebuilt.csv / .mat in the run folder.
% =====================================================================

clearvars;
scriptDir = fileparts(mfilename('fullpath'));
addpath(scriptDir, fullfile(scriptDir, 'utils'));
cfg = eeg_config({'eeglab_path', 'output_root'});
addpath(cfg.eeglab_path);
eeglab nogui;

TASK = upper(strtrim(getenv('EEG_TASK')));
if isempty(TASK), TASK = 'RAT'; end
OutputBase = fullfile(cfg.output_root, [TASK '_preprocessing'], cfg.run_name.(TASK));
OUT_CSV    = fullfile(OutputBase, 'QC_summary_rebuilt.csv');
OUT_MAT    = fullfile(OutputBase, 'QC_summary_rebuilt.mat');

% ---- as in EEG_preprocessing.m ----
ICLabelThresh = [
    NaN NaN;   %Brain
    0.8 1.0;   %Muscle
    0.8 1.0;   %Eye
    NaN NaN;   %Heart
    0.8 1.0;   %Line Noise
    NaN NaN;   %Channel Noise
    NaN NaN];  %Other
SPEAK_CODE   = 203; if strcmp(TASK, 'AUT'), SPEAK_CODE = 103; end
PSD_CHANS    = 1:64;
PSD_WINSEC   = 2;
PSD_OVERLAP  = 0.5;
FLAG_LINEFREQ = 60;
FLAG_WINHZ    = 6;
FLAG_DB       = 4;

% ---- find every PostICA set under the output tree ----
sets = dir(fullfile(OutputBase, '**', 'PostICA_*.set'));
if isempty(sets)
    error('No PostICA_*.set files found under %s', OutputBase);
end
fprintf('Found %d PostICA sets. Rebuilding QC table...\n', numel(sets));

QC = struct([]);
for i = 1:numel(sets)
    setFolder = sets(i).folder;
    setName   = sets(i).name;

    % subject / session from the folder path: .../OutputBase/<subject>/<session>
    [sesPath, sessionName] = fileparts(setFolder);
    [~, subjectID]         = fileparts(sesPath);
    stem    = erase(setName, '.set');
    bdfStem = erase(stem, ['PostICA_' subjectID '_' sessionName '_']);

    fprintf('  [%2d/%2d] %s / %s / %s\n', i, numel(sets), subjectID, sessionName, bdfStem);

    try
        EEG = pop_loadset('filename', setName, 'filepath', setFolder);

        % ---- channels ----
        if isfield(EEG.etc, 'clean_channel_mask')
            chMask       = logical(EEG.etc.clean_channel_mask(:))';
            nChanIn      = numel(chMask);
            nChanKept    = sum(chMask);
            nChanRemoved = sum(~chMask);
            if nChanRemoved > 0 && numel(EEG.chanlocs) == nChanIn
                chanRemovedStr = strjoin({EEG.chanlocs(~chMask).labels}, ' ');
            else
                chanRemovedStr = '';
            end
        else
            nChanIn = EEG.nbchan; nChanKept = EEG.nbchan; nChanRemoved = 0; chanRemovedStr = '';
        end
        dataRank = nChanKept;

        % ---- flagged samples ----
        if isfield(EEG.etc, 'bad_sample_mask')
            pctSampFlagged = 100 * mean(EEG.etc.bad_sample_mask);
        else
            pctSampFlagged = 0;
        end

        % ---- IC counts: reconstruct the flagging from stored classifications ----
        nICtotal = NaN; nICremoved = NaN; nMuscle = NaN; nEye = NaN; nLine = NaN; nOther = NaN;
        if isfield(EEG.etc,'ic_classification') && isfield(EEG.etc.ic_classification,'ICLabel')
            icl = EEG.etc.ic_classification.ICLabel;
            if isfield(icl,'orig_classifications') && ~isempty(icl.orig_classifications)
                cls = icl.orig_classifications;
            else
                cls = icl.classifications;   % kept components only
            end
            nICtotal = size(cls,1);
            flagged = false(nICtotal,1);
            for k = 1:size(ICLabelThresh,1)
                if ~any(isnan(ICLabelThresh(k,:)))
                    flagged = flagged | (cls(:,k) >= ICLabelThresh(k,1) & cls(:,k) <= ICLabelThresh(k,2));
                end
            end
            [~, maxClass] = max(cls, [], 2);
            nICremoved = sum(flagged);
            nMuscle = sum(flagged & maxClass==2);
            nEye    = sum(flagged & maxClass==3);
            nLine   = sum(flagged & maxClass==5);
            nOther  = nICremoved - nMuscle - nEye - nLine;
        end

        % ---- speak markers ----
        nSpeak = count_code(EEG.event, SPEAK_CODE);
        speechAware = nSpeak > 0;
        nReg = 0; speechS = 0;
        if isfield(EEG.etc, 'speech_regions') && ~isempty(EEG.etc.speech_regions)
            nReg = size(EEG.etc.speech_regions, 1);
            speechS = round(sum(diff(EEG.etc.speech_regions, 1, 2) + 1) / EEG.srate, 1);
        end

        % ---- residual line noise in the FINAL saved data ----
        [fv, pd] = psd_snapshot(EEG, PSD_CHANS, PSD_WINSEC, PSD_OVERLAP);
        [flagAfter, line60_after] = line_noise_flag(fv, pd, FLAG_LINEFREQ, FLAG_WINHZ, FLAG_DB);

        % ---- step-7 cleanup (Zapline-plus stores EEG.etc.zapline) ----
        if isfield(EEG.etc, 'zapline')
            lineCleanup = "zapline"; lineFlagged = true;
            zapNoiseFreq = NaN; zapNremove = NaN;
            try, zapNoiseFreq = EEG.etc.zapline.config.noisefreqs(1); catch, end
            try, zapNremove   = mean(EEG.etc.zapline.analyticsResults.NremoveFinal(:), 'omitnan'); catch, end
            line60_postICA = NaN;                 % pre-cleanup value not recoverable
        else
            lineCleanup = "none"; lineFlagged = false;
            zapNoiseFreq = NaN; zapNremove = NaN;
            line60_postICA = round(line60_after, 2);  % nothing changed it post-ICA
        end

        row = struct( ...
            'subject',             string(subjectID), ...
            'session',             string(sessionName), ...
            'file',                string(bdfStem), ...
            'n_chan_in',           nChanIn, ...
            'n_chan_removed',      nChanRemoved, ...
            'chan_removed',        string(chanRemovedStr), ...
            'pct_samples_removed', round(pctSampFlagged, 2), ...   % flagged (kept in the data)
            'data_rank',           dataRank, ...
            'n_IC_total',          nICtotal, ...
            'n_IC_removed',        nICremoved, ...
            'n_muscle_removed',    nMuscle, ...
            'n_eye_removed',       nEye, ...
            'n_line_removed',      nLine, ...
            'n_other_removed',     nOther, ...
            'line60_raw_db',       NaN, ...
            'line60_postICA_db',   line60_postICA, ...
            'line_flagged',        lineFlagged, ...
            'line_cleanup',        lineCleanup, ...
            'zap_noisefreq',       round(zapNoiseFreq, 2), ...
            'zap_nremove_mean',    round(zapNremove, 2), ...
            'line60_after_db',     round(line60_after, 2), ...
            'line_flagged_after',  flagAfter, ...
            'task',                string(TASK), ...
            'n_speak_markers',     nSpeak, ...
            'n_speech_regions',    nReg, ...
            'speech_s',            speechS, ...
            'speech_aware_ICA',    speechAware);
        if isempty(QC), QC = row; else, QC(end+1) = row; end %#ok<SAGROW>

    catch err
        warning('Skipped %s (%s)', setName, err.message);
    end
end

if isempty(QC)
    error('No QC rows built: no set could be loaded.');
end

T = struct2table(QC);
T = sortrows(T, {'subject','session','file'});
writetable(T, OUT_CSV);
save(OUT_MAT, 'T');
fprintf('\nRebuilt QC table: %d rows -> %s\n', height(T), OUT_CSV);
disp(T);


% =====================================================================
% local functions
% =====================================================================
function n = count_code(events, code)
n = 0;
if isempty(events), return; end
for k = 1:numel(events)
    t = events(k).type;
    if isnumeric(t)
        v = t;
    else
        num = regexp(num2str(t), '\d+', 'match', 'once');
        if isempty(num), continue; end
        v = str2double(num);
    end
    if mod(round(v),256) == code, n = n + 1; end
end
end
