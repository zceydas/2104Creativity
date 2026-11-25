% =====================================================================
% EEG_preprocessing.m
% ---------------------------------------------------------------------
% Preprocessing of the RAT or AUT recordings (BioSemi BDF, 64 scalp channels).
%
%   1  import, standard 10-05 channel locations, scalp channels only
%   2  resample to 512 Hz
%   3  line noise: CleanLine at 60 Hz (narrow band, rank-preserving)
%   4  clean_rawdata: 0.25-Hz high-pass (transition 0.25-0.75 Hz), flat (5 s),
%      correlation (0.8) and line-noise (4 SD) channel rejection, ASR burst
%      repair (SD 20). Bad time windows (clean_windows, max 25% bad channels,
%      power z > 7) are flagged in EEG.etc.bad_sample_mask but NOT removed, so
%      the timeline and all event markers are kept; analyses skip them.
%   5  speech-aware ICA (runica, full rank): trained on a 1-Hz high-passed copy
%      with speech periods and flagged windows left out; weights applied to
%      the 0.25-Hz data. ICLabel: muscle, eye and line-noise components with
%      probability >= 0.8 removed.
%   6  spherical interpolation of rejected channels, average reference
%   7  if 60-Hz line noise is still detected (Zapline-plus coarse rule:
%      peak > 4 dB above a 6-Hz baseline), Zapline-plus within 55-65 Hz
%      (fallback: wide CleanLine at 60/120/180 Hz)
%
% Speech periods (EEG.etc.speech_regions, [start end] samples) are saved for
% the feature scripts:
%   RAT: [space-bar press (203) - 0.412 s, insight-rating onset (204)]
%   AUT: [voice key (103) - 0.412 s, next green "+" (102) + 1 s]; the AUT task
%        stops each voice recording after ~1.06 s even mid-speech, so ongoing
%        speech re-triggers 103 and overlapping regions are merged.
%   If no end marker precedes the next trial, a region lasts 2 s.
%
% Outputs per recording (in <output_root>/<TASK>_preprocessing/<run>/<sub>/<ses>/):
% PreICA_*.set, PostICA_*.set (analysis data), PSD_*.png/.fig (spectrum after
% each step); QC_summary.csv/.mat in the run folder (one row per recording).
%
% Usage (paths from eeg_config.m):
%   EEG_TASK=RAT matlab -nodisplay -batch "EEG_preprocessing"
%   EEG_TASK=AUT matlab -nodisplay -batch "EEG_preprocessing"
%   EEG_ONLY_SUBJECTS="10 12"   process only these participants
% Recordings already processed (PostICA set exists) are skipped.
% =====================================================================

clearvars;
scriptDir = fileparts(mfilename('fullpath'));
addpath(scriptDir, fullfile(scriptDir, 'utils'));
cfg = eeg_config({'data_root', 'eeglab_path'});
if ~isempty(cfg.zapline_path), addpath(genpath(cfg.zapline_path)); end
addpath(cfg.eeglab_path);

TASK = upper(strtrim(getenv('EEG_TASK')));
if isempty(TASK), TASK = 'RAT'; end

% ICLabel thresholds [min max] per class; NaN = never removed
ICLabel = [
    NaN NaN;   % brain
    0.8 1.0;   % muscle
    0.8 1.0;   % eye
    NaN NaN;   % heart
    0.8 1.0;   % line noise
    NaN NaN;   % channel noise
    NaN NaN];  % other

% ---- event codes and speech regions -----------------------------------
LAGTIME      = 0.012;  % marker lag (s): speech starts slightly before the marker
PRE_BUFFER_S = 0.4;    % further back-off for pre-articulatory muscle activity
FIXED_DUR_S  = 2.0;    % speech duration if no end marker is found

switch TASK
    case 'RAT'
        % RATgame/RATtrialstructure.m
        FILE_GLOB     = '*RAT*.bdf';
        FIXATIONSTART = 200;
        SPEAK_CODE    = 203;   % space bar pressed: speech onset
        SPEECH_END    = 204;   % insight rating begins: speech is over
        SPEECH_TAIL_S = 0;
    case 'AUT'
        % AUT/AUTTrialstructure.m: 100 fixation -> 101 object word (3.2 s) ->
        % 102 green "+" (idea generation) -> 103 voice key (speech onset) ->
        % recording (~1.06 s) -> 102 again
        FILE_GLOB     = '*AUT*.bdf';
        FIXATIONSTART = 100;
        SPEAK_CODE    = 103;
        SPEECH_END    = 102;   % the next 102 after a 103 (recording stopped)
        SPEECH_TAIL_S = 1.0;   % speech may continue ~1 s past that 102
    otherwise
        error('Unknown EEG_TASK %s (use RAT or AUT)', TASK);
end
EXCLUDE_FILES = strcat(excluded_recordings(TASK), '.bdf');
fprintf('TASK = %s\n', TASK);

% ---- bad-window criterion (flagged, not removed) -----------------------
WINDOW_CRIT     = 0.25;      % max fraction of bad channels in a window
WINDOW_CRIT_TOL = [-Inf 7];  % power z-score tolerances

% ---- ICA training high-pass (Winkler et al. 2015; Klug & Gramann 2021) --
ICA_HP_HZ = 1;

% ---- channels: 1-64 scalp; 65-70 are BioSemi externals (EXG1-6) -------
N_SCALP = 64;

% ---- step 3: CleanLine before ICA ---------------------------------------
% Per-channel sinusoid subtraction keeps the data full rank for ICA (Zapline
% removes spatial components, so it is only used after ICA, in step 7).
EARLY_LINEFREQ   = 60;
EARLY_BANDWIDTH  = 2;    % ~59-61 Hz
EARLY_SCAN       = 0;    % no search for the peak frequency

% ---- line-noise flag: Zapline-plus coarse detection rule ---------------
% 6-Hz detection window (detectionWinsize), 4-dB threshold
% (coarseFreqDetectPowerDiff)
FLAG_LINEFREQ = 60;
FLAG_WINHZ    = 6;
FLAG_DB       = 4;

% ---- step 7: Zapline-plus on flagged recordings only -------------------
ZAP_MINFREQ = 55;       % search for the noise frequency within 55-65 Hz
ZAP_MAXFREQ = 65;
% fallback if Zapline-plus is not installed
FALLBACK_LINEFREQS  = [60 120 180];
FALLBACK_BANDWIDTH  = 8;
FALLBACK_SCAN       = 1;

% ---- spectra for QC ----------------------------------------------------
PSD_FOI      = [1 120];
PSD_WINSEC   = 2;
PSD_OVERLAP  = 0.5;
PSD_LINEFREQ = 60;
PSD_CHANS    = 1:64;     % scalp channels only
% =====================================================================

DIR = cfg.data_root;
OutputRoot = cfg.output_root;
OutputBase = fullfile(OutputRoot, [TASK '_preprocessing'], cfg.run_name.(TASK));
ChanLocsDir = fullfile(cfg.eeglab_path, 'plugins', 'dipfit', 'standard_BEM', 'elec', 'standard_1005.elc');

startDir = pwd; cd(cfg.eeglab_path);
eeglab nogui;
cd(startDir);
% In 'nogui' mode CleanLine's helper folders are not on the path. Add only
% those: genpath over all plugins shadows ICLabel's compiled MEX files.
plugDir = fullfile(cfg.eeglab_path, 'plugins');
d = dir(fullfile(plugDir, 'cleanline*'));
for k = find([d.isdir])
    addpath(genpath(fullfile(plugDir, d(k).name)));
end
assert(exist('hlp_varargin2struct', 'file') > 0, ...
    'cleanline helpers not found under %s -- check the cleanline plugin folder', plugDir);

if ~exist(OutputBase, 'dir')
    [ok, msg] = mkdir(OutputBase);
    if ~ok
        error('Cannot create %s (%s). Check write permission on %s, or set EEG_OUTPUT_ROOT to a folder you can write to.', ...
              OutputBase, msg, OutputRoot);
    end
end
fprintf('Output folder: %s\n', OutputBase);

HAVE_ZAPLINE = exist('clean_data_with_zapline_plus_eeglab_wrapper', 'file') == 2;
if HAVE_ZAPLINE
    disp('Zapline-plus found: flagged recordings will be cleaned with Zapline-plus.');
else
    warning('Zapline-plus not on the path: flagged recordings will be cleaned with wide CleanLine.');
end

% optional subset of participants (EEG_ONLY_SUBJECTS="10 12")
ONLY_SUBJECTS = [];
envSubs = strtrim(getenv('EEG_ONLY_SUBJECTS'));
if ~isempty(envSubs), ONLY_SUBJECTS = str2num(envSubs); end %#ok<ST2NM>
if ~isempty(ONLY_SUBJECTS), fprintf('Only subjects: %s\n', mat2str(ONLY_SUBJECTS)); end

% QC table: one row per recording; rows written by earlier runs into the same
% folder are kept for recordings not processed in this run.
QC = struct([]);
qcPath = fullfile(OutputBase, 'QC_summary.csv');
QC_prev = table();
if exist(qcPath, 'file'), QC_prev = readtable(qcPath, 'TextType', 'string'); end

% participants: folders sub-XXXXXXXX
subs = dir(fullfile(DIR, 'sub-*'));
subs = subs([subs.isdir]);
subs = subs(~startsWith({subs.name}, '.'));

for xloop = 1:length(subs)

    subjectID = subs(xloop).name;                 % e.g. sub-21040010
    subjectfolder = fullfile(DIR, subjectID);
    subjNumLoop = mod(str2double(regexp(subjectID, '\d+', 'match', 'once')), 10000);
    if ~isempty(ONLY_SUBJECTS) && ~ismember(subjNumLoop, ONLY_SUBJECTS), continue; end

    for sess = 0:2

        sessionName = sprintf('ses-%d', sess);
        eegFolder = fullfile(subjectfolder, sessionName, 'eeg');
        if ~exist(eegFolder, 'dir')
            eegFolder = fullfile(subjectfolder, sessionName); 
        end

        if ~exist(eegFolder, 'dir')
            continue; 
        end

        % task recordings in this session folder
        bdfFiles = dir(fullfile(eegFolder, FILE_GLOB));
        bdfFiles = bdfFiles(~startsWith({bdfFiles.name}, '.'));
        bdfFiles = bdfFiles(~startsWith({bdfFiles.name}, 'EMPTY', 'IgnoreCase', true));
        bdfFiles = bdfFiles(~ismember({bdfFiles.name}, EXCLUDE_FILES));
        if isempty(bdfFiles)
            continue;
        end

        Outputfolderpath = fullfile(OutputBase, subjectID, sessionName);
        if ~exist(Outputfolderpath, 'dir')
            mkdir(Outputfolderpath)
        end

        for f = 1:length(bdfFiles)

            bdfName = bdfFiles(f).name;
            bdfStem = erase(bdfName, '.bdf');

            postSetPath = fullfile(Outputfolderpath, ['PostICA_' subjectID '_' sessionName '_' bdfStem '.set']);
            if exist(postSetPath, 'file')
                disp(['Skipping (already processed): ' subjectID ' / ' sessionName ' / ' bdfName]);
                continue;
            end

            disp(['Processing: ' subjectID ' / ' sessionName ' / ' bdfName]);

            % spectra after each step, for the QC figure
            psdF = {}; psdP = {}; psdLabel = {};

            %% 1: import (BioSemi BDF)
            EEG = pop_biosig(fullfile(eegFolder, bdfName));

            %  channel locations, scalp channels only
            EEG = pop_chanedit(EEG, 'lookup', ChanLocsDir);
            EEG = pop_select(EEG, 'channel', 1:min(N_SCALP, EEG.nbchan));
            OGEEG = EEG;                    % full montage, for interpolation in step 6

            % --- PSD snapshot: raw -----------------------------------------
            [pf, pp] = psd_snapshot(EEG, PSD_CHANS, PSD_WINSEC, PSD_OVERLAP);
            psdF{end+1} = pf; psdP{end+1} = pp; psdLabel{end+1} = '1 raw';
            [~, line60_raw] = line_noise_flag(pf, pp, FLAG_LINEFREQ, FLAG_WINHZ, FLAG_DB);

            %% 2: resample
            EEG = pop_resample(EEG, 512);

            [pf, pp] = psd_snapshot(EEG, PSD_CHANS, PSD_WINSEC, PSD_OVERLAP);
            psdF{end+1} = pf; psdP{end+1} = pp; psdLabel{end+1} = '2 downsampled';

            %% 3: CleanLine at 60 Hz
            EEG = pop_cleanline(EEG, 'linefreqs', EARLY_LINEFREQ, ...
                                     'bandwidth', EARLY_BANDWIDTH, ...
                                     'scanforlines', EARLY_SCAN, ...
                                     'sigtype', 'Channels', ...
                                     'newversion', 0);

            [pf, pp] = psd_snapshot(EEG, PSD_CHANS, PSD_WINSEC, PSD_OVERLAP);
            psdF{end+1} = pf; psdP{end+1} = pp; psdLabel{end+1} = '3 line-noise removed';

            %% 4: high-pass, bad channels (removed, interpolated after ICA), ASR
            % ASR repairs bursts in place. Bad windows are flagged rather than cut,
            % because cutting also deletes the event markers inside them.
            rng(2104);                                   % RANSAC channel check is random
            EEG = pop_clean_rawdata(EEG,...
                'FlatlineCriterion',5,...
                'ChannelCriterion',0.8,...
                'LineNoiseCriterion',4,...
                'Highpass',[0.25 0.75],...
                'BurstCriterion',20,...
                'WindowCriterion','off', ...
                'BurstRejection','off',...
                'Distance','Euclidian');
            % window criterion as in clean_artifacts, applied to the repaired data;
            % only the mask is kept
            [~, keepMask] = clean_windows(EEG, WINDOW_CRIT, WINDOW_CRIT_TOL);
            EEG.etc.clean_sample_mask = logical(keepMask(:))';   % true = clean (clean_rawdata convention)
            EEG.etc.bad_sample_mask   = ~EEG.etc.clean_sample_mask;

            % channel rejection and flagged samples for QC
            if isfield(EEG.etc, 'clean_channel_mask')
                chMask         = logical(EEG.etc.clean_channel_mask(:))';
                nChanIn        = numel(chMask);
                nChanKept      = sum(chMask);
                nChanRemoved   = sum(~chMask);
                chanRemovedStr = strjoin({OGEEG.chanlocs(~chMask).labels}, ' ');
            else
                nChanIn        = OGEEG.nbchan;
                nChanKept      = OGEEG.nbchan;
                nChanRemoved   = 0;
                chanRemovedStr = '';
            end
            pctSampFlagged = 100 * mean(EEG.etc.bad_sample_mask);

            dataRank = nChanKept;   % ICA on the kept, not yet re-referenced channels

            [pf, pp] = psd_snapshot(EEG, PSD_CHANS, PSD_WINSEC, PSD_OVERLAP);
            psdF{end+1} = pf; psdP{end+1} = pp; psdLabel{end+1} = '4 chan reject + ASR';

            pop_saveset(EEG,'filename', ['PreICA_' subjectID '_' sessionName,'_' bdfStem], 'filepath', Outputfolderpath);

            %% 5: ICA trained on non-speech, non-flagged data (1-Hz high-passed copy)
            EEGtemp = EEG;
            fs = EEGtemp.srate;

            ev = EEGtemp.event;
            codes = nan(1, numel(ev));
            for k = 1:numel(ev)
                t = ev(k).type;
                if isnumeric(t)
                    codes(k) = t;
                else
                    num = regexp(num2str(t), '\d+', 'match', 'once');
                    if ~isempty(num), codes(k) = str2double(num); end
                end
            end
            codes = mod(round(codes), 256);
            lat = [ev.latency];

            speakIdx   = find(codes == SPEAK_CODE);
            endIdx     = find(codes == SPEECH_END);
            fixIdx     = find(codes == FIXATIONSTART);
            nSpeak     = numel(speakIdx);

            if isempty(speakIdx)
                warning('No speech markers (%d) in %s: ICA trained on all non-flagged data.', ...
                        SPEAK_CODE, bdfName);
                speechAware = false;
                EEGtemp.etc.speech_regions = zeros(0, 2);
                EEGtrain = EEGtemp;
                badReg = mask_regions(EEGtemp.etc.bad_sample_mask);
                if ~isempty(badReg), EEGtrain = eeg_eegrej(EEGtrain, badReg); end
                EEGtrain = pop_eegfiltnew(EEGtrain, 'locutoff', ICA_HP_HZ);
                EEGtrain = pop_runica(EEGtrain,'icatype','runica','concatcond','off');
                EEGtemp.icaweights  = EEGtrain.icaweights;
                EEGtemp.icasphere   = EEGtrain.icasphere;
                EEGtemp.icawinv     = EEGtrain.icawinv;
                EEGtemp.icachansind = EEGtrain.icachansind;
                EEGtemp = eeg_checkset(EEGtemp, 'ica');
                clear EEGtrain
            else
                speechAware = true;
                reg = zeros(numel(speakIdx), 2);
                for s = 1:numel(speakIdx)
                    sLat = lat(speakIdx(s));
                    startLat = sLat - LAGTIME*fs - PRE_BUFFER_S*fs;
                    nextEnd  = lat(endIdx(lat(endIdx) > sLat));
                    nextFix  = lat(fixIdx(lat(fixIdx) > sLat));     % next trial
                    if ~isempty(nextEnd) && (isempty(nextFix) || nextEnd(1) < nextFix(1))
                        endLat = nextEnd(1) + SPEECH_TAIL_S*fs;
                    else
                        endLat = sLat + FIXED_DUR_S*fs;
                    end
                    reg(s,:) = [startLat, endLat];
                end
                reg(:,1) = max(round(reg(:,1)), 1);
                reg(:,2) = min(round(reg(:,2)), EEGtemp.pnts);
                reg = reg(reg(:,2) > reg(:,1), :);

                reg = sortrows(reg);
                speechRegions = reg(1,:);
                for r = 2:size(reg,1)
                    if reg(r,1) <= speechRegions(end,2)+1
                        speechRegions(end,2) = max(speechRegions(end,2), reg(r,2));
                    else
                        speechRegions(end+1,:) = reg(r,:); 
                    end
                end

                EEGtemp.etc.speech_regions = speechRegions;   % [start end] samples
                % speech and flagged windows are left out of ICA training
                exclRegions = merge_regions([speechRegions; mask_regions(EEGtemp.etc.bad_sample_mask)]);
                EEGtrain = eeg_eegrej(EEGtemp, exclRegions);
                EEGtrain = pop_eegfiltnew(EEGtrain, 'locutoff', ICA_HP_HZ);
                EEGtrain = pop_runica(EEGtrain,'icatype','runica','concatcond','off');

                EEGtemp.icaweights  = EEGtrain.icaweights;
                EEGtemp.icasphere   = EEGtrain.icasphere;
                EEGtemp.icawinv     = EEGtrain.icawinv;
                EEGtemp.icachansind = EEGtrain.icachansind;
                EEGtemp = eeg_checkset(EEGtemp, 'ica');
                clear EEGtrain
            end

            EEGtemp = pop_iclabel(EEGtemp,'default');
            EEGtemp = pop_icflag(EEGtemp, ICLabel);

            rej         = logical(EEGtemp.reject.gcompreject(:));
            nICtotal    = numel(rej);
            nICremoved  = sum(rej);
            [~, maxClass] = max(EEGtemp.etc.ic_classification.ICLabel.classifications, [], 2);
            nMuscle     = sum(rej & maxClass == 2);
            nEye        = sum(rej & maxClass == 3);
            nLineIC     = sum(rej & maxClass == 5);
            nOtherRej   = nICremoved - nMuscle - nEye - nLineIC;

            fprintf('  %s / %s: rank %d | removed %d/%d chan, %d/%d ICs (%d musc, %d eye, %d line)\n', ...
                    subjectID, sessionName, dataRank, nChanRemoved, nChanIn, ...
                    nICremoved, nICtotal, nMuscle, nEye, nLineIC);

            classifications = EEGtemp.etc.ic_classification.ICLabel.classifications;
            EEGtemp = pop_subcomp(EEGtemp,[],0);
            EEGtemp.etc.ic_classification.ICLabel.orig_classifications = classifications;

            [pf, pp] = psd_snapshot(EEGtemp, PSD_CHANS, PSD_WINSEC, PSD_OVERLAP);
            psdF{end+1} = pf; psdP{end+1} = pp; psdLabel{end+1} = '5 post-ICA';

            %% 6: interpolate rejected channels, average reference
            EEGtemp = pop_interp(EEGtemp, eeg_mergelocs(OGEEG.chanlocs), 'spherical');

            EEGtemp = pop_reref(EEGtemp, []);

            [pf, pp] = psd_snapshot(EEGtemp, PSD_CHANS, PSD_WINSEC, PSD_OVERLAP);
            psdF{end+1} = pf; psdP{end+1} = pp; psdLabel{end+1} = '6 interp + reref';
            [flagFinal, line60_final] = line_noise_flag(pf, pp, FLAG_LINEFREQ, FLAG_WINHZ, FLAG_DB);

            %% 7: residual line noise: Zapline-plus if still flagged
            zapApplied      = false;
            zapMethod       = "none";
            zapNoiseFreq    = NaN;
            zapNremoveMean  = NaN;
            line60_after    = line60_final;
            flagAfter       = flagFinal;

            if flagFinal
                if HAVE_ZAPLINE
                    zapMethod = "zapline";
                    zapCfg = struct('noisefreqs', [], ...      % detected within min/maxfreq
                                    'minfreq',    ZAP_MINFREQ, ...
                                    'maxfreq',    ZAP_MAXFREQ, ...
                                    'plotResults', 0);
                    EEGtemp.icaact = [];
                    try
                        EEGtemp = clean_data_with_zapline_plus_eeglab_wrapper(EEGtemp, zapCfg);
                        zapApplied = true;
                        try, zapNoiseFreq   = EEGtemp.etc.zapline.config.noisefreqs(1); catch, end
                        try, zapNremoveMean = mean(EEGtemp.etc.zapline.analyticsResults.NremoveFinal(:), 'omitnan'); catch, end
                    catch err
                        warning('Zapline-plus failed on %s (%s): using CleanLine.', bdfName, err.message);
                        zapMethod = "cleanline_fallback";
                        EEGtemp.icaact = [];
                        EEGtemp = pop_cleanline(EEGtemp, 'linefreqs', FALLBACK_LINEFREQS, ...
                                                'bandwidth', FALLBACK_BANDWIDTH, 'scanforlines', FALLBACK_SCAN, ...
                                                'sigtype', 'Channels', 'newversion', 0);
                        zapApplied = true;
                    end
                else
                    zapMethod = "cleanline_fallback";
                    EEGtemp.icaact = [];
                    EEGtemp = pop_cleanline(EEGtemp, 'linefreqs', FALLBACK_LINEFREQS, ...
                                            'bandwidth', FALLBACK_BANDWIDTH, 'scanforlines', FALLBACK_SCAN, ...
                                            'sigtype', 'Channels', 'newversion', 0);
                    zapApplied = true;
                end

                [pf, pp] = psd_snapshot(EEGtemp, PSD_CHANS, PSD_WINSEC, PSD_OVERLAP);
                psdF{end+1} = pf; psdP{end+1} = pp; psdLabel{end+1} = ['7 ' char(zapMethod)];
                [flagAfter, line60_after] = line_noise_flag(pf, pp, FLAG_LINEFREQ, FLAG_WINHZ, FLAG_DB);

                if flagAfter, statusStr = 'still flagged'; else, statusStr = 'cleared'; end
                fprintf('    line flag: 60 Hz %.1f dB -> %s -> %.1f dB (%s)\n', ...
                        line60_final, char(zapMethod), line60_after, statusStr);
            end

            POSTstudy = pop_saveset(EEGtemp,'filename', ['PostICA_' subjectID '_' sessionName, '_' bdfStem], 'filepath',Outputfolderpath);

            % spectra after each step
            pngPath = fullfile(Outputfolderpath, ['PSD_' subjectID '_' sessionName '_' bdfStem '.png']);
            figPath = fullfile(Outputfolderpath, ['PSD_' subjectID '_' sessionName '_' bdfStem '.fig']);
            plot_and_save_psd(psdF, psdP, psdLabel, PSD_FOI, PSD_LINEFREQ, pngPath, figPath);

            % flagged recordings: channels with the most line noise
            if flagFinal
                chanPng = fullfile(Outputfolderpath, ['PSDchan_' subjectID '_' sessionName '_' bdfStem '.png']);
                plot_channelwise_psd(EEGtemp, PSD_CHANS, PSD_WINSEC, PSD_OVERLAP, ...
                                     PSD_FOI, PSD_LINEFREQ, chanPng);
            end

            % QC row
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
                'n_line_removed',      nLineIC, ...
                'n_other_removed',     nOtherRej, ...
                'line60_raw_db',       round(line60_raw, 2), ...
                'line60_postICA_db',   round(line60_final, 2), ...
                'line_flagged',        flagFinal, ...
                'line_cleanup',        zapMethod, ...
                'zap_noisefreq',       round(zapNoiseFreq, 2), ...
                'zap_nremove_mean',    round(zapNremoveMean, 2), ...
                'line60_after_db',     round(line60_after, 2), ...
                'line_flagged_after',  flagAfter, ...
                'task',                string(TASK), ...
                'n_speak_markers',     nSpeak, ...
                'n_speech_regions',    size(EEGtemp.etc.speech_regions, 1), ...
                'speech_s',            round(sum(diff(EEGtemp.etc.speech_regions, 1, 2) + 1) / EEGtemp.srate, 1), ...
                'speech_aware_ICA',    speechAware);
            if isempty(QC), QC = row; else, QC(end+1) = row; end %#ok<SAGROW>

            writetable(qc_merge(QC_prev, struct2table(QC)), qcPath);

        end
        
    end
end

% ---- QC table ----------------------------------------------------------
if ~isempty(QC)
    T = qc_merge(QC_prev, struct2table(QC));
    writetable(T, qcPath);
    save(fullfile(OutputBase, 'QC_summary.mat'), 'T');
    fprintf('\n===== QC SUMMARY (%d files) =====\n', height(T));
    disp(T);
    nFlag  = sum([QC.line_flagged]);
    nAfter = sum([QC.line_flagged_after]);
    fprintf('%d recording(s) flagged for line noise after ICA; %d still flagged after cleanup.\n', nFlag, nAfter);
    fprintf('Saved: %s\n', fullfile(OutputBase, 'QC_summary.csv'));
else
    disp('No recordings processed in this run (all skipped or none found).');
end

% =====================================================================
% local functions
% =====================================================================
function T = qc_merge(Tprev, Tnew)
% earlier QC rows for files not processed in this run + this run's rows
if isempty(Tprev) || height(Tprev) == 0, T = Tnew; return; end
keep = ~ismember(string(Tprev.subject) + "|" + string(Tprev.session) + "|" + string(Tprev.file), ...
                 string(Tnew.subject) + "|" + string(Tnew.session) + "|" + string(Tnew.file));
try
    T = [Tprev(keep, :); Tnew];
catch
    T = Tnew;   % column sets differ: keep only this run's rows
end
end

function plot_channelwise_psd(EEG, chans, winSec, overlap, foi, linefreq, pngPath)
% All channels (grey), their mean (black) and the 5 channels with the most
% power at linefreq (coloured, labelled).
data = EEG.data;
if ndims(data) == 3, data = reshape(data, size(data,1), []); end
if isempty(chans), chans = 1:size(data,1); end
chans = chans(chans >= 1 & chans <= size(data,1));
psdAll = []; f = [];
for i = 1:numel(chans)
    [pxx, fv] = local_welch(double(data(chans(i),:)), EEG.srate, winSec, overlap);
    if isempty(psdAll), psdAll = zeros(numel(chans), numel(pxx)); f = fv; end
    psdAll(i,:) = 10*log10(pxx + eps);
end
m = (f >= foi(1)) & (f <= foi(2));
fig = figure('Color','w','Position',[100 100 950 580],'Visible','off'); hold on;
plot(f(m), psdAll(:,m).', 'Color', [0.7 0.7 0.7 0.5]);
hMean = plot(f(m), mean(psdAll(:,m),1), 'k', 'LineWidth', 2);
pk = (f >= linefreq-1.5) & (f <= linefreq+1.5);
[~, ord] = sort(max(psdAll(:,pk), [], 2), 'descend');
nTop = min(5, numel(ord)); cols = lines(nTop);
hTop = gobjects(1, nTop); lbl = cell(1, nTop);
for i = 1:nTop
    ci = ord(i);
    hTop(i) = plot(f(m), psdAll(ci,m), 'Color', cols(i,:), 'LineWidth', 1.2);
    if chans(ci) <= numel(EEG.chanlocs) && ~isempty(EEG.chanlocs(chans(ci)).labels)
        lbl{i} = EEG.chanlocs(chans(ci)).labels;
    else
        lbl{i} = sprintf('ch%d', chans(ci));
    end
end
xline(linefreq, ':', sprintf('%d Hz', linefreq), 'Color',[0.55 0.55 0.55], ...
      'FontSize', 8, 'HandleVisibility','off');
legend([hMean hTop], [{'channel mean'} lbl], 'Location','northeast','Interpreter','none');
xlim(foi); grid on; box on;
xlabel('Frequency (Hz)'); ylabel('Power (dB, 10\cdotlog_{10} \muV^2/Hz)');
[~, stem] = fileparts(pngPath);
title([stem '  (worst channels at line freq)'], 'Interpreter','none');
try, print(fig, pngPath, '-dpng', '-r150'); catch e, warning('PNG save failed: %s', e.message); end
close(fig);
end

function plot_and_save_psd(psdF, psdP, labels, foi, linefreq, pngPath, figPath)
fig = figure('Color', 'w', 'Position', [100 100 950 580], 'Visible', 'off'); hold on;
cols = lines(numel(psdF)); h = gobjects(1, numel(psdF));
for i = 1:numel(psdF)
    fi = psdF{i}; pi_ = psdP{i};
    m  = (fi >= foi(1)) & (fi <= foi(2));
    h(i) = plot(fi(m), pi_(m), 'Color', cols(i,:), 'LineWidth', 1.5);
end
if ~isempty(linefreq) && linefreq > 0
    for hz = linefreq:linefreq:foi(2)
        xline(hz, ':', sprintf('%d Hz', hz), 'Color', [0.55 0.55 0.55], ...
              'LabelVerticalAlignment', 'bottom', 'FontSize', 8, 'HandleVisibility', 'off');
    end
end
set(gca, 'XScale', 'linear'); xlim(foi); grid on; box on;
xlabel('Frequency (Hz)'); ylabel('Power (dB, 10\cdotlog_{10} \muV^2/Hz)');
legend(h, labels, 'Location', 'northeast', 'Interpreter', 'none');
[~, stem] = fileparts(pngPath);
title(stem, 'Interpreter', 'none');
try, print(fig, pngPath, '-dpng', '-r150'); catch e, warning('PNG save failed: %s', e.message); end
try, savefig(fig, figPath);              catch e, warning('FIG save failed: %s', e.message); end
close(fig);
end


function R = mask_regions(m)
% [start end] sample rows for runs of true in logical mask m
m = logical(m(:))';
d = diff([false m false]);
R = [find(d == 1)' (find(d == -1) - 1)'];
end

function R = merge_regions(R)
% sort and merge overlapping / adjacent [start end] rows
if isempty(R), return; end
R = sortrows(R);
out = R(1,:);
for r = 2:size(R,1)
    if R(r,1) <= out(end,2) + 1, out(end,2) = max(out(end,2), R(r,2));
    else, out(end+1,:) = R(r,:); end %#ok<AGROW>
end
R = out;
end
