% Issue 2050, post hoc: the water balance that JonKing93/pdsi averages into its coefficients, for the divisions in
% /work/data. This file is ours; soilMoisture.m is the mounted copy, as published or with the floored loss.
% The start of the calibration years repeats jk_run_all.m: ten years of mean climate from full layers.
addpath('/work/upstream');
Pin = load('/work/data/precip_in.txt'); PEin = load('/work/data/pet_in.txt'); awc = load('/work/data/awc.txt');
n_years = size(Pin, 2) / 12; yrs = 1895:(1894 + n_years); calib = yrs >= 1931 & yrs <= 1990;
for k = 1:size(Pin, 1)
    P = reshape(Pin(k, :)', [12, n_years])(:, calib); PE = reshape(PEin(k, :)', [12, n_years])(:, calib);
    s = soilMoisture(repmat(mean(P, 2), [10, 1]), repmat(mean(PE, 2), [10, 1]), 1, awc(k) - 1, 1, awc(k) - 1, 1);
    s = soilMoisture(P(:), PE(:), 1, awc(k) - 1, s.ssi(end-11), s.sui(end-11), 2);
    balance = [s.loss, s.ploss, s.et, s.r, s.pr, s.ro, s.pro];
    save('-ascii', '-double', sprintf('/work/out/balance_%d.txt', k), 'balance');
end
