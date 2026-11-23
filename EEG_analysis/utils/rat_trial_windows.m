function W = rat_trial_windows(codes, lats, isBoundary, trialNo, fs, C, P)
% RAT_TRIAL_WINDOWS  Per-trial analysis windows for the RAT, in samples.
%
% For each prompt onset (C.IDEA) that is followed by a response keypress
% (C.SPEAK) before the next prompt:
%   fix     : fixation period before the prompt  [C.FIXSTART -> C.FIXEND]
%   think   : [prompt + P.STIM_SKIP_S, keypress - P.SPEECH_PREP_S]
%             (skips the visual evoked response at prompt onset and the
%             pre-articulatory motor preparation before the keypress)
%   preresp : the last P.PRERESP_S seconds of the think window
%             (response-locked; where pre-insight alpha effects are reported)
% A window is NaN (unusable) if it is shorter than its minimum length or
% contains a 'boundary' event (a discontinuity where data were removed).
%
% Output W: struct array, one element per prompt, with fields
%   trial, think, preresp, fix ([start end] samples or [NaN NaN]),
%   think_s (analysed think duration, s), rt_s (prompt -> keypress, s),
%   responded (logical), think_status: 'ok' | 'no_response' | 'too_long' |
%   'too_short' | 'boundary' (why a think window was or was not kept)
ideaIx  = find(codes == C.IDEA);
speakIx = find(codes == C.SPEAK);
fsIx    = find(codes == C.FIXSTART);
feIx    = find(codes == C.FIXEND);
bLat    = lats(isBoundary);

W = struct('trial', {}, 'think', {}, 'preresp', {}, 'fix', {}, ...
           'think_s', {}, 'rt_s', {}, 'responded', {}, 'think_status', {});
for a = 1:numel(ideaIx)
    s0 = lats(ideaIx(a));
    nextIdea = lats(ideaIx(lats(ideaIx) > s0));
    if isempty(nextIdea), nextIdea = inf; else, nextIdea = nextIdea(1); end
    w.trial = trialNo(ideaIx(a));
    w.think = [NaN NaN]; w.preresp = [NaN NaN]; w.fix = [NaN NaN];
    w.think_s = NaN; w.rt_s = NaN; w.responded = false; w.think_status = 'no_response';

    % --- response keypress for this trial
    sp = lats(speakIx(lats(speakIx) > s0 & lats(speakIx) < nextIdea));
    if ~isempty(sp)
        sp = sp(1);
        w.responded = true;
        w.rt_s = (sp - s0) / fs;
        t0 = s0 + round(P.STIM_SKIP_S * fs);
        t1 = sp - round(P.SPEECH_PREP_S * fs);
        if w.rt_s > P.MAX_THINK_S
            w.think_status = 'too_long';
        elseif (t1 - t0) / fs < P.MIN_WIN_S
            w.think_status = 'too_short';
        elseif has_boundary(bLat, t0, t1)
            w.think_status = 'boundary';
        else
            w.think_status = 'ok';
            w.think = [round(t0) round(t1)];
            w.think_s = (t1 - t0) / fs;
            p0 = t1 - round(P.PRERESP_S * fs);
            if p0 >= t0 && ~has_boundary(bLat, p0, t1)
                w.preresp = [round(p0) round(t1)];
            end
        end
    end

    % --- fixation immediately preceding this prompt
    prevIdea = lats(ideaIx(lats(ideaIx) < s0));
    if isempty(prevIdea), prevIdea = -inf; else, prevIdea = prevIdea(end); end
    fS = lats(fsIx(lats(fsIx) < s0 & lats(fsIx) > prevIdea));
    fE = lats(feIx(lats(feIx) <= s0 & lats(feIx) > prevIdea));
    if ~isempty(fS) && ~isempty(fE)
        f0 = fS(end); f1 = fE(end);
        if f1 > f0 && (f1 - f0) / fs >= P.MIN_FIX_S && ~has_boundary(bLat, f0, f1)
            w.fix = [round(f0) round(f1)];
        end
    end
    W(end+1) = w; %#ok<AGROW>
end
end

function tf = has_boundary(bLat, a, b)
tf = any(bLat > a & bLat < b);
end
