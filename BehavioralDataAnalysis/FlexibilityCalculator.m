% =====================================================================
% FlexibilityCalculator.m
% ---------------------------------------------------------------------
% AUT flexibility from the category-coded responses
% (aut_all_items_coded.csv, written by classify_aut_all_items.py):
%   per item      : number of distinct categories among the responses
%   per session   : mean over the session's three items (= AUT_Flexibility
%                   in EBRWMC_Updated.csv)
% Outputs (current folder): flexibility_by_item.csv,
% flexibility_by_session.csv
% =====================================================================
clearvars;
inFile = "aut_all_items_coded.csv";

T = readtable(inFile, 'TextType', 'string');
need = ["Subject" "Session" "Dose" "item" "category"];
missing = need(~ismember(need, string(T.Properties.VariableNames)));
if ~isempty(missing), error("Missing columns: %s", strjoin(missing, ", ")); end
T.item = lower(strtrim(string(T.item)));
T.category = strtrim(string(T.category));
T.Dose = strtrim(string(T.Dose));
T = T(~ismissing(T.category) & T.category ~= "", :);

% distinct categories per participant x session x item
[G, subj, sess, dose, item] = findgroups(T.Subject, T.Session, T.Dose, T.item);
flex = splitapply(@(c) numel(unique(c)), T.category, G);
byItem = table(subj, sess, dose, item, flex, ...
    'VariableNames', ["Subject", "Session", "Dose", "Item", "Flexibility"]);

% mean over items per participant x session
[G2, subj2, sess2, dose2] = findgroups(byItem.Subject, byItem.Session, byItem.Dose);
bySession = table(subj2, sess2, dose2, splitapply(@mean, byItem.Flexibility, G2), ...
    splitapply(@numel, byItem.Flexibility, G2), ...
    'VariableNames', ["Subject", "Session", "Dose", "Flexibility", "n_items"]);

writetable(byItem, "flexibility_by_item.csv");
writetable(bySession, "flexibility_by_session.csv");
fprintf('Saved flexibility_by_item.csv (%d rows) and flexibility_by_session.csv (%d rows)\n', ...
        height(byItem), height(bySession));
