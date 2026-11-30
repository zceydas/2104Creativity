% =====================================================================
% collect_rat_trials.m  (MATLAB version of collect_rat_trials.py)
% ---------------------------------------------------------------------
% Stacks every trial-level RAT results file
%   <ROOT>/sub-*/ses-*/RATtask_ID_*_SessionNo*_Data Folder/TestResults*.xlsx
% (written by RATgame/RATtask.m) into one table, adding participant, EEG
% session folder (ses-0/1/2), task session number (1/2/3) and dose.
%
% RATtask.m columns: TrialNo (presentation order 1-30 = EEG test_trial),
% Example1-3, Solution, ReadTime, RT (s from prompt to keypress or deadline),
% Recordtime (0 = no response), TaskType, Insight (1-6). Any further columns
% (e.g. accuracy scoring) are kept.
%
% Outputs (in the current folder): RAT_trials.csv (one row per trial) and
% RAT_trials_files.csv (one row per file, for checking duplicates).
% Paths: EEG_analysis/eeg_config.m (data_root, alloc_xlsx).
% =====================================================================
clearvars;
addpath(fullfile(fileparts(mfilename('fullpath')), '..', 'EEG_analysis'));
cfg = eeg_config({'data_root', 'alloc_xlsx'});
ROOT       = cfg.data_root;
ALLOC_XLSX = cfg.alloc_xlsx;
OUT_DIR    = pwd;

files = dir(fullfile(ROOT, 'sub-*', 'ses-*', 'RATtask_ID_*_Data Folder', 'TestResults*.xlsx'));
files = files(~startsWith({files.name}, '~$'));          % skip Excel lock files
fprintf('Found %d TestResults files\n', numel(files));

alloc = readtable(ALLOC_XLSX, 'VariableNamingRule', 'preserve');
vn = alloc.Properties.VariableNames;
pid  = alloc{:, find(contains(lower(vn), 'partic'), 1)};
dose = string(alloc{:, find(contains(lower(vn), 'dose'), 1)});
sesA = alloc{:, find(contains(lower(vn), 'session'), 1)};

T = {}; inv = {};
for i = 1:numel(files)
    f = fullfile(files(i).folder, files(i).name);
    sub = str2double(regexp(f, 'sub-\d{4}(\d{4})', 'tokens', 'once'));
    sesFolder = string(regexp(f, '(ses-\d+)', 'tokens', 'once'));
    tsTok = regexp(files(i).folder, 'SessionNo(\d+)', 'tokens', 'once');
    if isempty(tsTok), taskSes = NaN; else, taskSes = str2double(tsTok{1}); end
    try
        d = readtable(f, 'VariableNamingRule', 'preserve');
    catch err
        inv(end+1,:) = {string(f), sub, sesFolder, taskSes, NaN, "", string(err.message)}; %#ok<SAGROW>
        continue
    end
    k = find(pid == sub & sesA == taskSes, 1);
    if isempty(k), thisDose = ""; else, thisDose = dose(k); end
    n = height(d);
    d = [table(repmat(sub, n, 1), repmat(sesFolder, n, 1), repmat(taskSes, n, 1), ...
               repmat(thisDose, n, 1), 'VariableNames', {'Participant.ID','ses_folder','Session','Dose'}), ...
         d, table(repmat(string(files(i).name), n, 1), 'VariableNames', {'source_file'})];
    T{end+1} = d; %#ok<SAGROW>
    inv(end+1,:) = {string(f), sub, sesFolder, taskSes, n, ...
                    strjoin(string(d.Properties.VariableNames(5:end-1)), '|'), ""}; %#ok<SAGROW>
end

INV = cell2table(inv, 'VariableNames', {'file','subject','ses_folder','task_session','n_rows','columns','error'});
writetable(INV, fullfile(OUT_DIR, 'RAT_trials_files.csv'));

% stack (files can differ in extra columns: union of columns, missing = empty)
vlists  = cellfun(@(t) t.Properties.VariableNames, T, 'UniformOutput', false);
allVars = unique([vlists{:}], 'stable');
for i = 1:numel(T)
    miss = setdiff(allVars, T{i}.Properties.VariableNames, 'stable');
    for m = miss, T{i}.(m{1}) = strings(height(T{i}), 1); end
    T{i} = T{i}(:, allVars);
    % make types consistent across files
    for v = 1:numel(allVars)
        if ~isnumeric(T{i}.(allVars{v})), T{i}.(allVars{v}) = string(T{i}.(allVars{v})); end
    end
end
OUT = vertcat(T{:});
if ismember('Recordtime', OUT.Properties.VariableNames)
    rt = OUT.Recordtime; if ~isnumeric(rt), rt = str2double(rt); end
    OUT.Responded = rt > 0;
end
writetable(OUT, fullfile(OUT_DIR, 'RAT_trials.csv'));

% ---- checks
fprintf('Wrote %d trials from %d files -> %s\n', height(OUT), numel(T), fullfile(OUT_DIR, 'RAT_trials.csv'));
fprintf('\nColumns: %s\n', strjoin(string(OUT.Properties.VariableNames), ', '));
[g, s, sf] = findgroups(INV.subject, INV.ses_folder);
cnt = splitapply(@numel, INV.subject, g);
fprintf('\nSessions with more than one TestResults file:\n');
if any(cnt > 1), disp(table(s(cnt>1), sf(cnt>1), cnt(cnt>1), 'VariableNames', {'subject','ses_folder','n_files'}));
else, fprintf('  none\n'); end
fprintf('\nFiles without exactly 30 trials:\n');
bad = INV(INV.n_rows ~= 30, {'subject','ses_folder','n_rows','file'});
if height(bad), disp(bad); else, fprintf('  none\n'); end
fprintf('\nFolder / SessionNo mismatches (expected SessionNo = ses + 1):\n');
sesNum = str2double(extractAfter(INV.ses_folder, 'ses-'));
mm = INV(INV.task_session ~= sesNum + 1, {'subject','ses_folder','task_session','file'});
if height(mm), disp(mm); else, fprintf('  none\n'); end
fprintf('\nTrials with no dose (not in allocation file): %d\n', sum(OUT.Dose == ""));
