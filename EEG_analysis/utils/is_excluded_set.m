function tf = is_excluded_set(setName, task)
% IS_EXCLUDED_SET  True if a PostICA_<subject>_<session>_<bdf stem>.set file
% comes from one of excluded_recordings(task).
tf = any(endsWith(setName, strcat('_', excluded_recordings(task), '.set')));
end
