function [codes, lats, isBoundary, trialNo, nTrialsOrig] = eeg_event_codes(EEG, trialCode)
% EEG_EVENT_CODES  Numeric trigger codes, latencies, boundary flags and the
% ORIGINAL trial number of each event.
%
%   [codes, lats, isBoundary, trialNo] = eeg_event_codes(EEG, trialCode)
%
%   codes      : 1 x nEvents trigger code (mod 256), NaN for non-numeric
%   lats       : 1 x nEvents latency in samples
%   isBoundary : 1 x nEvents true for EEGLAB 'boundary' events (data removed
%                by ASR / rejection, i.e. a discontinuity in the data)
%   trialNo    : 1 x nEvents; for events whose code == trialCode, the trial's
%                position among ALL trialCode events in the ORIGINAL recording
%                (via EEG.urevent), so trial numbers stay aligned with the
%                behavioural file even if cleaning deleted some events.
%                NaN for other events.
%   nTrialsOrig: number of trialCode events in the ORIGINAL recording (from
%                EEG.urevent; falls back to the surviving events).
ev = EEG.event;
nTrialsOrig = NaN;
n = numel(ev);
codes = nan(1, n); lats = nan(1, n); isBoundary = false(1, n); trialNo = nan(1, n);
for k = 1:n
    t = ev(k).type;
    if ischar(t) || isstring(t)
        if strcmpi(strtrim(char(t)), 'boundary'), isBoundary(k) = true; end
        num = regexp(char(t), '\d+', 'match', 'once');
        if ~isempty(num), codes(k) = mod(round(str2double(num)), 256); end
    elseif isnumeric(t) && ~isempty(t)
        codes(k) = mod(round(double(t)), 256);
    end
    lats(k) = ev(k).latency;
end

if nargin < 2 || isempty(trialCode), return; end

% Original trial numbering from urevent, if available
haveUr = isfield(EEG, 'urevent') && ~isempty(EEG.urevent) && isfield(ev, 'urevent');
if haveUr
    urc = nan(1, numel(EEG.urevent));
    for u = 1:numel(EEG.urevent)
        t = EEG.urevent(u).type;
        if isnumeric(t) && ~isempty(t), urc(u) = mod(round(double(t)), 256);
        else
            num = regexp(char(t), '\d+', 'match', 'once');
            if ~isempty(num), urc(u) = mod(round(str2double(num)), 256); end
        end
    end
    urTrial = cumsum(urc == trialCode);
    nTrialsOrig = urTrial(end);
    for k = find(codes == trialCode)
        u = ev(k).urevent;
        if ~isempty(u) && u >= 1 && u <= numel(urTrial), trialNo(k) = urTrial(u); end
    end
end
% Fallback (no urevent): order among surviving events -- may misalign if
% cleaning removed trial onsets; flagged by the caller.
if all(isnan(trialNo(codes == trialCode)))
    idx = find(codes == trialCode);
    trialNo(idx) = 1:numel(idx);
end
if isnan(nTrialsOrig), nTrialsOrig = sum(codes == trialCode); end
end
