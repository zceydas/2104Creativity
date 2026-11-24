function [W, info] = aut_item_windows(codes, lats, fs, C, P, bad, speech)
% AUT_ITEM_WINDOWS  Analysis windows for the AUT, in samples.
%
%   [W, info] = aut_item_windows(codes, lats, fs, C, P, bad, speech)
%
%   codes, lats : trigger codes and latencies (samples) of the cleaned set,
%                 in time order (bad stretches are flagged, not cut, so all
%                 markers survive)
%   bad         : n x 2 [start end] samples to exclude (flagged artefact)
%   speech      : m x 2 [start end] samples of speech (EEG.etc.speech_regions)
%
% Task (github.com/zceydas/AUT, AUTTrialstructure.m), per item:
%   100 fixation (4-5 s) -> 101 -> object word on screen (3.2 s) ->
%   102 green "+" (silent idea generation) -> 103 voice key (speech onset) ->
%   recording, stopped after ~1.06 s by ListenToSilence.m -> 102 -> ...
%   until 180 s of non-recording time. 1 practice item (Pen) + 3 test items;
%   the LAST P.N_TEST items of a recording are the test items.
%
% Windows per test item (each split around bad and speech intervals; pieces
% >= P.MIN_WIN_S kept):
%   fix   : [100 + P.FIX_SKIP_S, 101]
%   word  : [101 + P.STIM_SKIP_S, first 102]          (reading the object word)
%   think : one per 102 -> 103 gap of >= P.MERGE_S, and the last 102 -> item end:
%           [102 + P.SKIP_AFTER_S, 103 - P.PRE_SPEECH_S]  (or -> item end)
%           Gaps < P.MERGE_S are speech continuations (the 103 that ends them
%           does not start a new response).
%   Each think window records the response it precedes (resp_no, counting
%   utterances in the item: a 103 starts an utterance unless it follows a
%   short gap), so EEG before an idea can be linked to that idea.
%
% Output W (struct array, one element per window):
%   item, item_test (1-3), kind ('fix'|'word'|'think'), pieces (k x 2),
%   dur_s, gap_s, resp_no (NaN for the final interval and non-think windows),
%   t_on_task_s (window start relative to the item's first 102)
% info: n_items, n_test_items, n_102, n_103, n_utterances, n_gaps_merged
codes = codes(:)'; lats = lats(:)';
if nargin < 6 || isempty(bad), bad = zeros(0, 2); end
if nargin < 7 || isempty(speech), speech = zeros(0, 2); end
excl = sortrows([bad; speech]);
minLen = round(P.MIN_WIN_S * fs);

fixT = lats(codes == C.FIXSTART);
nItems = numel(fixT);
firstTest = max(1, nItems - P.N_TEST + 1);
recEnd = max(lats) + 1;

W = struct('item', {}, 'item_test', {}, 'kind', {}, 'pieces', {}, 'dur_s', {}, ...
           'gap_s', {}, 'resp_no', {}, 't_on_task_s', {});
info = struct('n_items', nItems, 'n_test_items', nItems - firstTest + 1, ...
              'n_102', 0, 'n_103', 0, 'n_utterances', 0, 'n_gaps_merged', 0);

for it = firstTest:nItems
    t0 = fixT(it);
    t1 = recEnd; if it < nItems, t1 = fixT(it + 1); end
    in = lats >= t0 & lats < t1;
    c = codes(in); l = lats(in);
    wordT = l(c == C.WORD); ideaT = l(c == C.IDEA); speakT = l(c == C.SPEAK);
    info.n_102 = info.n_102 + numel(ideaT); info.n_103 = info.n_103 + numel(speakT);
    itest = it - firstTest + 1;
    if isempty(ideaT), continue; end
    taskStart = ideaT(1);
    itemEnd = min(t1, taskStart + round(P.ITEM_MAX_S * fs) + round(numel(speakT) * 1.1 * fs));

    % fixation and word reading
    if ~isempty(wordT)
        add('fix', t0 + round(P.FIX_SKIP_S * fs), wordT(1), NaN, NaN);
        add('word', wordT(1) + round(P.STIM_SKIP_S * fs), ideaT(1) - 1, NaN, NaN);
    end

    % idea-generation gaps
    nUtt = 0;
    for k = 1:numel(ideaT)
        nxtSpeak = speakT(speakT > ideaT(k));
        nxtIdea  = ideaT(ideaT > ideaT(k));
        if ~isempty(nxtSpeak) && (isempty(nxtIdea) || nxtSpeak(1) < nxtIdea(1))
            g1 = nxtSpeak(1); endsInSpeech = true;
        else
            g1 = itemEnd; endsInSpeech = false;
        end
        gap = (g1 - ideaT(k)) / fs;
        if endsInSpeech && gap < P.MERGE_S
            info.n_gaps_merged = info.n_gaps_merged + 1;
            if nUtt == 0, nUtt = 1; end   % an answer given straight away still counts
            continue                      % otherwise a speech continuation, not a new response
        end
        if endsInSpeech, nUtt = nUtt + 1; rno = nUtt; else, rno = NaN; end
        a = ideaT(k) + round(P.SKIP_AFTER_S * fs);
        b = g1 - endsInSpeech * round(P.PRE_SPEECH_S * fs);
        add('think', a, b, gap, rno);
    end
    info.n_utterances = info.n_utterances + nUtt;
end

    function add(kind, a, b, gap, rno)
        a = round(a); b = round(b);
        if b - a < minLen, return; end
        pcs = split_excluding(a, b, excl, minLen);
        if isempty(pcs), return; end
        w.item = it; w.item_test = itest; w.kind = kind; w.pieces = pcs;
        w.dur_s = sum(pcs(:,2) - pcs(:,1) + 1) / fs; w.gap_s = gap; w.resp_no = rno;
        w.t_on_task_s = (a - taskStart) / fs;
        W(end+1) = w;
    end
end

function pcs = split_excluding(a, b, bad, minLen)
% Pieces of [a, b] (integer samples) that avoid every excluded interval,
% each >= minLen samples long.
pcs = zeros(0, 2);
cur = a;
if ~isempty(bad)
    for k = find(bad(:,1) <= b & bad(:,2) >= a)'
        if bad(k,1) - 1 - cur >= minLen, pcs(end+1,:) = [cur, bad(k,1) - 1]; end %#ok<AGROW>
        cur = max(cur, bad(k,2) + 1);
    end
end
if b - cur >= minLen, pcs(end+1,:) = [cur, b]; end
end
