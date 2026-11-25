function stems = excluded_recordings(task)
% EXCLUDED_RECORDINGS  BDF files (names without extension) that are not
% analysed because the session's complete recording is in another file.
% See BehavioralDataAnalysis/PROTOCOL_DEVIATIONS.md.
switch upper(task)
    case 'RAT'
        stems = {'sub-21040075-ses-0-RAT'};        % aborted first attempt; RAT-2 is complete
    case 'AUT'
        stems = {'sub-21040012_ses0_AUT', ...      % practice item only (test items: _AUT_test)
                 'sub-21040012_ses0_AUT2', ...     % two-response fragment
                 'sub-21040075-ses-0-AUT-2'};      % one-item restart; main file is complete
    otherwise
        error('Unknown task %s', task);
end
end
