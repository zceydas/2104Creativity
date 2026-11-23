function W = rat_trial_windows(codes, lats, isBoundary, trialNo, fs, C, P)
% RAT_TRIAL_WINDOWS  Per-trial analysis windows for the RAT, in samples.
%
% For EVERY prompt onset (C.IDEA), responded or not:
%   think   : thinking epoch after the prompt, [prompt + P.STIM_SKIP_S, end]
%             end = keypress (C.SPEAK) - P.SPEECH_PREP_S   if the participant responded
%                 = end of the response period              if not (timeout): the first
%                   of C.RATE (rating screen), C.FIXSTART or the next C.IDEA, or
%                   prompt + P.TIME_LIMIT_S if that is set (not NaN)
%             The epoch is split at 'boundary' events (data removed by ASR); every
%             unbroken piece >= P.MIN_WIN_S is kept (think_pieces, k x 2).
%   preresp : last P.PRERESP_S s before keypress - P.SPEECH_PREP_S (responded
%             trials only; must be unbroken)
%   fix     : fixation before the prompt [C.FIXSTART -> C.FIXEND] (must be unbroken)
%
% Output W: struct array, one element per prompt, with fields
%   trial        original trial number (see eeg_event_codes)
%   responded    true if a keypress followed the prompt before the next prompt
%   rt_s         prompt -> keypress (s), NaN for timeouts
%   think_pieces k x 2 [start end] samples (k = 0 if unusable)
%   think_s      total analysed thinking time (s)
%   think_status 'ok' | 'no_end' | 'too_long' | 'too_short' | 'fragmented'
%   preresp, fix [start end] or [NaN NaN]
ideaIx  = find(codes == C.IDEA);
speakIx = find(codes == C.SPEAK);
fsIx    = find(codes == C.FIXSTART);
feIx    = find(codes == C.FIXEND);
endCodes = [C.RATE C.FIXSTART C.IDEA];
bLat    = sort(lats(isBoundary));

W = struct('trial', {}, 'responded', {}, 'rt_s', {}, 'think_pieces', {}, ...
           'think_s', {}, 'think_status', {}, 'preresp', {}, 'fix', {});
for a = 1:numel(ideaIx)
    s0 = lats(ideaIx(a));
    nextIdea = lats(ideaIx(lats(ideaIx) > s0));
    if isempty(nextIdea), nextIdea = inf; else, nextIdea = nextIdea(1); end

    w.trial = trialNo(ideaIx(a));
    w.responded = false; w.rt_s = NaN;
    w.think_pieces = zeros(0, 2); w.think_s = 0; w.think_status = 'no_end';
    w.preresp = [NaN NaN]; w.fix = [NaN NaN];

    % --- end of the thinking epoch
    sp = lats(speakIx(lats(speakIx) > s0 & lats(speakIx) < nextIdea));
    if ~isempty(sp)
        sp = sp(1);
        w.responded = true;
        w.rt_s = (sp - s0) / fs;
        t1 = sp - round(P.SPEECH_PREP_S * fs);
    else
        e = lats(ismember(codes, endCodes) & lats > s0);
        if isempty(e), t1 = NaN; else, t1 = min(e); end
        % if the task's response time limit is known, end timeouts there
        if isfield(P, 'TIME_LIMIT_S') && ~isnan(P.TIME_LIMIT_S)
            t1 = min(t1, s0 + round(P.TIME_LIMIT_S * fs));
        end
    end
    t0 = s0 + round(P.STIM_SKIP_S * fs);

    if ~isnan(t1)
        if (t1 - s0) / fs > P.MAX_TRIAL_S
            w.think_status = 'too_long';            % missing marker guard
        elseif (t1 - t0) / fs < P.MIN_WIN_S
            w.think_status = 'too_short';
        else
            pcs = split_at_boundaries(round(t0), round(t1), bLat, round(P.MIN_WIN_S * fs));
            if isempty(pcs)
                w.think_status = 'fragmented';
            else
                w.think_status = 'ok';
                w.think_pieces = pcs;
                w.think_s = sum(pcs(:,2) - pcs(:,1)) / fs;
            end
        end
    end

    % --- response-locked window (responded trials, unbroken)
    if w.responded && ~isnan(t1)
        p0 = t1 - round(P.PRERESP_S * fs);
        if p0 >= t0 && ~any(bLat > p0 & bLat < t1)
            w.preresp = [round(p0) round(t1)];
        end
    end

    % --- fixation immediately preceding this prompt (unbroken)
    prevIdea = lats(ideaIx(lats(ideaIx) < s0));
    if isempty(prevIdea), prevIdea = -inf; else, prevIdea = prevIdea(end); end
    fS = lats(fsIx(lats(fsIx) < s0 & lats(fsIx) > prevIdea));
    fE = lats(feIx(lats(feIx) <= s0 & lats(feIx) > prevIdea));
    if ~isempty(fS) && ~isempty(fE)
        f0 = fS(end); f1 = fE(end);
        if f1 > f0 && (f1 - f0) / fs >= P.MIN_FIX_S && ~any(bLat > f0 & bLat < f1)
            w.fix = [round(f0) round(f1)];
        end
    end
    W(end+1) = w; %#ok<AGROW>
end
end

function pcs = split_at_boundaries(a, b, bLat, minLen)
% Unbroken pieces of [a, b] between boundary events, each >= minLen samples.
cuts = bLat(bLat > a & bLat < b);
edges = [a, cuts; cuts, b]';            % one row per piece
keep = (edges(:,2) - edges(:,1)) >= minLen;
pcs = edges(keep, :);
end
