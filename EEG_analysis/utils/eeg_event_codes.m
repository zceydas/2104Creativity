function E = eeg_event_codes(EEG, trialCode)
% EEG_EVENT_CODES  Trigger codes and bookkeeping for the surviving events of
% a cleaned EEG set, linked to the ORIGINAL recording via EEG.urevent.
%
%   E = eeg_event_codes(EEG, trialCode)
%
%   E.codes       1 x nEvents trigger code (mod 256), NaN for non-numeric
%   E.lats        1 x nEvents latency in samples (cleaned data)
%   E.isBoundary  1 x nEvents true for 'boundary' events (data removed by
%                 ASR / rejection, i.e. a discontinuity in the data)
%   E.evUr        1 x nEvents index of each event in EEG.urevent (NaN if none)
%   E.urCodes     1 x nUrevents trigger codes of the ORIGINAL recording ([] if
%                 EEG.urevent is unavailable)
%   E.trialNo     1 x nEvents; for trialCode events, the trial's position among
%                 ALL trialCode events in the original recording, so numbering
%                 survives cleaning that deleted some events. NaN otherwise.
%   E.nTrialsOrig number of trialCode events in the original recording
%   E.haveUr      true if the urevent link is available
ev = EEG.event;
n = numel(ev);
E.codes = nan(1, n); E.lats = nan(1, n); E.isBoundary = false(1, n);
E.evUr = nan(1, n); E.trialNo = nan(1, n); E.urCodes = []; E.nTrialsOrig = NaN;
for k = 1:n
    E.codes(k) = code_of(ev(k).type);
    t = ev(k).type;
    if (ischar(t) || isstring(t)) && strcmpi(strtrim(char(t)), 'boundary'), E.isBoundary(k) = true; end
    E.lats(k) = ev(k).latency;
    if isfield(ev, 'urevent') && ~isempty(ev(k).urevent), E.evUr(k) = ev(k).urevent; end
end

E.haveUr = isfield(EEG, 'urevent') && ~isempty(EEG.urevent) && ...
           all(~isnan(E.evUr(E.codes == trialCode)));
if E.haveUr
    E.urCodes = arrayfun(@(u) code_of(u.type), EEG.urevent);
    urTrial = cumsum(E.urCodes == trialCode);
    E.nTrialsOrig = urTrial(end);
    k = find(E.codes == trialCode);
    E.trialNo(k) = urTrial(E.evUr(k));
else
    % Fallback: order among surviving events (may misalign if cleaning removed
    % trial onsets; reported as urevent_ok = 0 in the session summary).
    k = find(E.codes == trialCode);
    E.trialNo(k) = 1:numel(k);
    E.nTrialsOrig = numel(k);
end
end

function c = code_of(t)
c = NaN;
if isnumeric(t) && ~isempty(t)
    c = mod(round(double(t)), 256);
elseif ischar(t) || isstring(t)
    num = regexp(char(t), '\d+', 'match', 'once');
    if ~isempty(num), c = mod(round(str2double(num)), 256); end
end
end
