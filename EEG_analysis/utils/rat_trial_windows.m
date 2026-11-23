function W = rat_trial_windows(E, fs, C, P)
% RAT_TRIAL_WINDOWS  Per-trial analysis windows for the RAT, in samples.
%
% E comes from eeg_event_codes(EEG, C.IDEA).
%
% Task structure (RATgame, RATtrialstructure.m / RATtask.m):
%   200 fixation cross on -> 4-5 s -> 201 -> 202 immediately, words appear on the
%   next screen flip; 203 = space bar pressed (speech follows while it is held);
%   timeout after 30 s from 202 (design.trialdeadline), then 2 s with the words
%   still on screen, then 204 (insight rating). 5 practice trials with the same
%   codes precede the 30 test trials, so the LAST P.N_TEST prompts in the
%   original recording are the test trials.
%
% Events are assigned to trials through the ORIGINAL event sequence
% (EEG.urevent): an event belongs to the trial of the last 202 before it. This
% matters because ASR removes data together with the events inside it, so a
% missing 202 must not make the next trial's 203 look like this trial's response.
%
% For every surviving TEST prompt:
%   think   : [prompt + P.STIM_SKIP_S, end]
%             end = keypress - P.SPEECH_PREP_S          if the participant responded
%                 = prompt + P.TIME_LIMIT_S (deadline)  if they did not (capped by
%                   the trial's rating / next-fixation marker if that comes first)
%             excluded intervals (E.bad: 'boundary' cuts or stretches flagged bad)
%             are cut out; remaining pieces >= P.MIN_WIN_S are kept.
%   preresp : last P.PRERESP_S s before keypress - P.SPEECH_PREP_S (unbroken)
%   fix     : [this trial's 200 + P.FIX_SKIP_S, its 201], flagged stretches cut
%             out; k x 2 pieces >= P.MIN_FIX_S (empty if none)
%
% Output W (one element per surviving prompt):
%   trial, practice, test_trial, responded, rt_s, think_pieces (k x 2),
%   think_s, think_status, preresp, fix
%   think_status: 'ok' | 'practice' | 'response_lost' (the trial had a response
%   but its 203 was removed with the data, so the epoch end is unknown) |
%   'bad_timing' (RT beyond the deadline) | 'too_short' | 'fragmented'
codes = E.codes; lats = E.lats;
ideaIx = find(codes == C.IDEA);
% Excluded intervals: 'boundary' cuts and stretches flagged bad but kept in the
% data (see bad_intervals.m). Default: boundaries only.
if isfield(E, 'bad'), bad = E.bad;
else, b = round(lats(E.isBoundary)); bad = [b(:) b(:)]; end
nPractice = max(0, E.nTrialsOrig - P.N_TEST);
tol = round(0.5 * fs);                      % timing tolerance at the deadline

W = struct('trial', {}, 'practice', {}, 'test_trial', {}, 'responded', {}, 'rt_s', {}, ...
           'think_pieces', {}, 'think_s', {}, 'think_status', {}, 'preresp', {}, 'fix', {});
for a = 1:numel(ideaIx)
    k  = ideaIx(a);
    s0 = lats(k);
    w.trial = E.trialNo(k);
    w.practice = w.trial <= nPractice;
    if w.practice, w.test_trial = NaN; else, w.test_trial = w.trial - nPractice; end
    w.responded = false; w.rt_s = NaN;
    w.think_pieces = zeros(0, 2); w.think_s = 0; w.think_status = 'ok';
    w.preresp = [NaN NaN]; w.fix = zeros(0, 2);

    % ---- events of this trial (and the fixation that preceded it)
    if E.haveUr
        u  = E.evUr(k);
        uNext = find(E.urCodes == C.IDEA & (1:numel(E.urCodes)) > u, 1);
        if isempty(uNext), uNext = numel(E.urCodes) + 1; end
        uPrev = find(E.urCodes == C.IDEA & (1:numel(E.urCodes)) < u, 1, 'last');
        if isempty(uPrev), uPrev = 0; end
        inTrial = E.evUr > u & E.evUr < uNext;
        inFix   = E.evUr > uPrev & E.evUr < u;
        origResp = any(E.urCodes(u+1:uNext-1) == C.SPEAK);
    else
        nextIdea = min([lats(ideaIx(lats(ideaIx) > s0)), inf]);
        prevIdea = max([lats(ideaIx(lats(ideaIx) < s0)), -inf]);
        inTrial = lats > s0 & lats < nextIdea;
        inFix   = lats > prevIdea & lats < s0;
        origResp = any(inTrial & codes == C.SPEAK);
    end

    % ---- fixation (practice included only so the loop stays simple; not used)
    fS = lats(inFix & codes == C.FIXSTART); fE = lats(inFix & codes == C.FIXEND);
    if ~isempty(fS) && ~isempty(fE)
        f0 = round(fS(end) + P.FIX_SKIP_S * fs); f1 = round(fE(end));
        if (f1 - f0) / fs >= P.MIN_FIX_S
            % like the thinking epoch: cut out flagged stretches, keep clean
            % pieces >= P.MIN_FIX_S (eye movements around word onset otherwise
            % cost whole fixation windows)
            w.fix = split_excluding(f0, f1, bad, round(P.MIN_FIX_S * fs));
        end
    end

    if w.practice
        w.think_status = 'practice'; w.fix = zeros(0, 2);
        W(end+1) = w; %#ok<AGROW>
        continue
    end

    % ---- end of the thinking epoch
    t0 = round(s0 + P.STIM_SKIP_S * fs);
    sp = lats(inTrial & codes == C.SPEAK);
    if origResp && isempty(sp)
        w.responded = true; w.think_status = 'response_lost';
        W(end+1) = w; %#ok<AGROW>
        continue
    end
    if ~isempty(sp)
        sp = sp(1);
        w.responded = true;
        w.rt_s = (sp - s0) / fs;
        if sp - s0 > P.TIME_LIMIT_S * fs + tol
            w.think_status = 'bad_timing';
            W(end+1) = w; %#ok<AGROW>
            continue
        end
        t1 = round(sp - P.SPEECH_PREP_S * fs);
    else
        t1 = round(s0 + P.TIME_LIMIT_S * fs);
        e = lats(inTrial & ismember(codes, [C.RATE C.FIXSTART]));
        if ~isempty(e), t1 = min(t1, round(min(e))); end
    end

    if (t1 - t0) / fs < P.MIN_WIN_S
        w.think_status = 'too_short';
    else
        pcs = split_excluding(t0, t1, bad, round(P.MIN_WIN_S * fs));
        if isempty(pcs)
            w.think_status = 'fragmented';
        else
            w.think_pieces = pcs;
            w.think_s = sum(pcs(:,2) - pcs(:,1)) / fs;
        end
    end

    % ---- response-locked window (responded trials, unbroken)
    if w.responded && strcmp(w.think_status, 'ok')
        p0 = round(t1 - P.PRERESP_S * fs);
        if p0 >= t0 && ~overlaps(bad, p0, t1)
            w.preresp = [p0 t1];
        end
    end
    W(end+1) = w; %#ok<AGROW>
end
end

function tf = overlaps(bad, a, b)
tf = any(bad(:,1) <= b & bad(:,2) >= a);
end

function pcs = split_excluding(a, b, bad, minLen)
% Pieces of [a, b] (integer samples) that avoid every bad interval, each
% >= minLen samples long.
pcs = zeros(0, 2);
cur = a;
for k = find(bad(:,1) <= b & bad(:,2) >= a)'
    if bad(k,1) - 1 - cur >= minLen, pcs(end+1,:) = [cur, bad(k,1) - 1]; end %#ok<AGROW>
    cur = max(cur, bad(k,2) + 1);
end
if b - cur >= minLen, pcs(end+1,:) = [cur, b]; end
end
