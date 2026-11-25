function cfg = eeg_config_local()
% Copy this file to eeg_config_local.m (not tracked by git) and fill in the
% paths for your machine. Environment variables override these values; see
% eeg_config.m.
cfg.data_root    = '/path/to/source_data';                 % contains sub-*/ses-*/
cfg.alloc_xlsx   = '/path/to/Allocations.xlsx';
cfg.eeglab_path  = '/path/to/eeglab2024.2';
cfg.zapline_path = '/path/to/zapline-plus';                % optional
% cfg.output_root = '/path/to/outputs';                    % default: <data_root>/outputs
end
