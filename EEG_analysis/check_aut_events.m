% =====================================================================
% check_aut_events.m
% ---------------------------------------------------------------------
% Event-marker check for the AUT recordings (no preprocessing): timing of the
% voice key and the amount of silent idea-generation time per session. Its
% results set the AUT window rules in EEG_preprocessing.m and
% utils/aut_item_windows.m.
%
% AUT task (github.com/zceydas/AUT, AUTTrialstructure.m):
%   100 fixation (4-5 s) -> 101 -> object word on screen 3.2 s -> green "+"
%   and 102 (idea generation) -> 103 when the microphone level exceeds 0.1
%   (voice key: speech onset) -> recording until "silence" -> back to green "+"
%   and 102 again ... until 180 s of non-recording time per item.
%   1 practice item (Pen), then 3 test items.
%   ListenToSilence.m stops the recording when the last 500 audio samples
%   (~11 ms) contain any value below 0.1, checked every 1 s. Because a speech
%   waveform crosses zero constantly, recordings stop after ~1 s even while the
%   participant is still talking, and continued speech re-triggers 103 within
%   a fraction of a second. Short 102 -> 103 gaps are therefore speech
%   continuations, not silent thinking.
%
% Silent thinking windows (per 102 -> 103 gap, and the last 102 -> end of item):
%   gap >= MERGE_S, then [102 + SKIP_AFTER_S, 103 - PRE_SPEECH_S], kept if >= MIN_WIN_S
%
% Outputs (in pwd): aut_event_check_items.csv (one row per test item),
% aut_event_check_gaps.csv (every 102 -> 103 gap), and a printed summary.
% Usage (paths from eeg_config.m):  matlab -nodisplay -batch "check_aut_events"
% =====================================================================
clearvars;
scriptDir = fileparts(mfilename('fullpath'));
addpath(scriptDir);
cfg = eeg_config({'data_root', 'eeglab_path'});
addpath(cfg.eeglab_path); eeglab nogui;
DIR = cfg.data_root;

C = struct('FIX', 100, 'WORD', 101, 'IDEA', 102, 'SPEAK', 103);
MERGE_S      = 1.0;   % 102 -> 103 gaps shorter than this = speech continuation
SKIP_AFTER_S = 1.0;   % drop the first second after 102 (speech tail)
PRE_SPEECH_S = 0.5;   % drop the last 0.5 s before speech onset (articulation)
MIN_WIN_S    = 1.0;   % keep windows of at least 1 s
ITEM_MAX_S   = 180;   % task deadline per item (non-recording time)

items = {}; gaps = {};
subs = dir(fullfile(DIR, 'sub-*')); subs = subs([subs.isdir]);
for s = 1:numel(subs)
  for sess = 0:2
    sesName = sprintf('ses-%d', sess);
    base = fullfile(DIR, subs(s).name, sesName);
    eegDir = fullfile(base, 'eeg'); if ~exist(eegDir, 'dir'), eegDir = base; end
    bdfs = dir(fullfile(eegDir, '*AUT*.bdf'));
    bdfs = bdfs(~startsWith({bdfs.name}, {'.', 'EMPTY'}));
    for f = 1:numel(bdfs)
      try
        EEG = pop_biosig(fullfile(eegDir, bdfs(f).name), 'channels', 1);   % only the events are needed
      catch err
        fprintf('  could not read %s: %s\n', bdfs(f).name, err.message); continue
      end
      fs = EEG.srate;
      typ = {EEG.event.type}; codes = nan(1, numel(typ));
      for k = 1:numel(typ)
        if isnumeric(typ{k}), codes(k) = typ{k}; else, codes(k) = str2double(typ{k}); end
      end
      lat = [EEG.event.latency] / fs;                      % seconds
      ev = ismember(codes, [C.FIX C.WORD C.IDEA C.SPEAK]);
      codes = codes(ev); lat = lat(ev);
      itemStart = lat(codes == C.FIX);
      nItems = numel(itemStart);
      recEnd = EEG.pnts / fs;
      for it = 1:nItems
        isPractice = nItems >= 4 && it == 1;            % first of 4 = practice (Pen)
        t0 = itemStart(it);
        t1 = recEnd; if it < nItems, t1 = itemStart(it + 1); end
        in = lat >= t0 & lat < t1; c = codes(in); l = lat(in);
        ideaT = l(c == C.IDEA); speakT = l(c == C.SPEAK);
        % record periods: 103 -> next 102
        recDur = nan(numel(speakT), 1);
        for k = 1:numel(speakT)
          nx = ideaT(ideaT > speakT(k)); if ~isempty(nx), recDur(k) = nx(1) - speakT(k); end
        end
        % thinking gaps: each 102 -> next 103 (or -> end of item if none)
        usable = 0; nGap = 0; nShort = 0; nLong = 0; nMerged = 0;
        for k = 1:numel(ideaT)
          nx = speakT(speakT > ideaT(k));
          nextIdea = ideaT(ideaT > ideaT(k));
          if ~isempty(nx) && (isempty(nextIdea) || nx(1) < nextIdea(1))
            g = nx(1) - ideaT(k); endsInSpeech = true;
          else
            g = min(t1, ideaT(k) + ITEM_MAX_S) - ideaT(k); endsInSpeech = false;
          end
          nGap = nGap + 1;
          if g < MERGE_S, nMerged = nMerged + 1; else
            w = g - SKIP_AFTER_S - endsInSpeech * PRE_SPEECH_S;
            if w >= MIN_WIN_S, usable = usable + w; nLong = nLong + 1; else, nShort = nShort + 1; end
          end
          gaps(end+1, :) = {subs(s).name, sesName, bdfs(f).name, it, isPractice, g, endsInSpeech}; %#ok<SAGROW>
        end
        items(end+1, :) = {subs(s).name, sesName, bdfs(f).name, it, isPractice, ...
          numel(ideaT), numel(speakT), nGap - nMerged, nMerged, median(recDur, 'omitnan'), ...
          mean(recDur < 1.5, 'omitnan'), usable, nLong}; %#ok<SAGROW>
      end
    end
  end
end
I = cell2table(items, 'VariableNames', {'subject','session','file','item','practice', ...
  'n_102','n_103','n_responses_merged','n_gaps_lt_merge','median_record_s', ...
  'prop_record_lt_1p5s','usable_silent_s','n_usable_windows'});
G = cell2table(gaps, 'VariableNames', {'subject','session','file','item','practice','gap_s','ends_in_speech'});
writetable(I, 'aut_event_check_items.csv'); writetable(G, 'aut_event_check_gaps.csv');

T = I(~I.practice, :);
fprintf('\n%d AUT recordings, %d test items\n', numel(unique(T.file)), height(T));
fprintf('Test items per recording: %s\n', mat2str(unique(groupcounts(T.file))'));
fprintf('103 (voice-key) events per item: median %g (range %g-%g)\n', median(T.n_103), min(T.n_103), max(T.n_103));
fprintf('Recording period 103 -> 102: median %.2f s; %.0f%% of recordings < 1.5 s\n', ...
  median(T.median_record_s, 'omitnan'), 100 * mean(T.prop_record_lt_1p5s, 'omitnan'));
gt = G.gap_s(~G.practice);
fprintf('102 -> 103 gaps: %.0f%% < %.1f s (speech continuations), median of the rest %.1f s\n', ...
  100 * mean(gt < MERGE_S), MERGE_S, median(gt(gt >= MERGE_S)));
fprintf('Responses after merging: median %g per item\n', median(T.n_responses_merged));
[g, f] = findgroups(T.file); us = splitapply(@sum, T.usable_silent_s, g);
fprintf('Usable silent thinking per recording: median %.0f s (range %.0f-%.0f s)\n', median(us), min(us), max(us));
fprintf('Wrote aut_event_check_items.csv and aut_event_check_gaps.csv in %s\n', pwd);

% ---- behavioural side: AUTTestResults (one row per recording period)
R = dir(fullfile(DIR, 'sub-*', 'ses-*', 'AUT_ID_*_Data Folder', 'AUTTestResults*.xlsx'));
R = R(~startsWith({R.name}, '~$'));
rt = [];
for k = 1:numel(R)
  try
    d = readtable(fullfile(R(k).folder, R(k).name), 'VariableNamingRule', 'preserve');
    rt = [rt; d.Recordtime(d.Recordtime > 0)]; %#ok<AGROW>
  catch
  end
end
fprintf('\nAUTTestResults files: %d; recording periods: %d\n', numel(R), numel(rt));
if ~isempty(rt)
  fprintf('Recordtime (s): median %.2f, 10th-90th pct %.2f-%.2f; %.0f%% between 0.9 and 1.2 s\n', ...
    median(rt), prctile(rt, 10), prctile(rt, 90), 100 * mean(rt > 0.9 & rt < 1.2));
end
