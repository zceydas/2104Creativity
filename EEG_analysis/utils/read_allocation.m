function A = read_allocation(xlsx)
% READ_ALLOCATION  Unblinded allocation table -> participant, task session
% (1-3) and condition ("baseline" | "placebo" | "drug").
% EEG session folders ses-0/1/2 correspond to task sessions 1/2/3.
T = readtable(xlsx);
T.Properties.VariableNames = matlab.lang.makeValidName(T.Properties.VariableNames);
vn = lower(T.Properties.VariableNames);
A.pid     = T{:, find(contains(vn, 'partic'), 1)};
A.session = T{:, find(contains(vn, 'session'), 1)};
dose      = string(T{:, find(contains(vn, 'dose'), 1)});
A.cond = strings(size(dose));
A.cond(contains(lower(dose), 'placebo'))  = "placebo";
A.cond(contains(lower(dose), 'baseline')) = "baseline";
A.cond(contains(dose, 'mg'))              = "drug";
end
