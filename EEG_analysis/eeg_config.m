function cfg = eeg_config(required)
% EEG_CONFIG  Locations used by the EEG scripts.
%
%   cfg = eeg_config()            all fields (empty if not set)
%   cfg = eeg_config(required)    error if any field named in the cell array
%                                 `required` is empty
%
% Each field is taken from its environment variable if set, otherwise from
% eeg_config_local.m (an untracked file; copy eeg_config_local_template.m and
% fill in your paths).
%
%   field         environment variable   contents
%   data_root     EEG_DATA_ROOT          folder with the sub-*/ses-*/ folders
%                                        (BDF recordings and task output files)
%   alloc_xlsx    EEG_ALLOC_XLSX         allocation table (participant, session, dose)
%   eeglab_path   EEGLAB_PATH            EEGLAB installation folder
%   zapline_path  ZAPLINE_PATH           Zapline-plus plugin folder (optional)
%   output_root   EEG_OUTPUT_ROOT        preprocessing output; default <data_root>/outputs
%
% Preprocessing writes to <output_root>/<TASK>_preprocessing/<run_name.(TASK)>/.
cfg = struct('data_root', '', 'alloc_xlsx', '', 'eeglab_path', '', ...
             'zapline_path', '', 'output_root', '');
if exist('eeg_config_local', 'file') == 2
    loc = eeg_config_local();
    f = fieldnames(loc);
    for k = 1:numel(f), cfg.(f{k}) = loc.(f{k}); end
end
env = {'data_root', 'EEG_DATA_ROOT'; 'alloc_xlsx', 'EEG_ALLOC_XLSX'; ...
       'eeglab_path', 'EEGLAB_PATH'; 'zapline_path', 'ZAPLINE_PATH'; ...
       'output_root', 'EEG_OUTPUT_ROOT'};
for k = 1:size(env, 1)
    v = strtrim(getenv(env{k, 2}));
    if ~isempty(v), cfg.(env{k, 1}) = v; end
end
if isempty(cfg.output_root) && ~isempty(cfg.data_root)
    cfg.output_root = fullfile(cfg.data_root, 'outputs');
end
cfg.run_name = struct('RAT', 'run_20261123_ica1hz', 'AUT', 'run_20261124_ica1hz');

if nargin > 0
    for k = 1:numel(required)
        if isempty(cfg.(required{k}))
            v = env{strcmp(env(:, 1), required{k}), 2};
            error(['eeg_config: %s is not set. Set the environment variable %s ' ...
                   'or add it to eeg_config_local.m (see eeg_config_local_template.m).'], ...
                  required{k}, v);
        end
    end
end
end
