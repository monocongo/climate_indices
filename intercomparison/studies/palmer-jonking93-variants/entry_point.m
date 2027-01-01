% Issue 2050, post hoc: JonKing93/pdsi through its own entry point, for the divisions in /work/data. This file is ours.
% /work/extra/pdsi_stages.m is a copy of upstream pdsi.m that also returns its coefficients (entry_point.py writes it).
addpath('/work/upstream'); addpath('/work/extra');
T = load('/work/data/temp_c.txt'); Pin = load('/work/data/precip_in.txt');  % degrees C; inches
awc = load('/work/data/awc.txt'); lat = load('/work/data/lat.txt');         % inches; degrees north
years = [1895, 1894 + size(Pin, 2) / 12]; names = {'alpha', 'beta', 'gamma', 'delta', 'Kprime', 'K', 'trat', 'pr', 'pro', 'ploss', 'D'};
all = struct();
for k = 1:size(Pin, 1)
    args = {T(k, :)', Pin(k, :)' * 25.4, years, lat(k), 25.4, (awc(k) - 1) * 25.4, [1931 1990]};
    [x, xm, z, pe] = pdsi(args{:});
    [x2, xm2, z2, pe2, s] = pdsi_stages(args{:});
    assert(isequal(x, x2) && isequal(xm, xm2) && isequal(z, z2) && isequal(pe, pe2), 'the copy does not repeat pdsi()');
    s.trat = s.w - 2.8 + zeros(12, 1); s.X = x; s.Xm = xm; s.Z = z; s.PE = pe;
    for n = [names, {'X', 'Xm', 'Z', 'PE'}]
        all.(n{1})(k, :) = s.(n{1})(:)';
    end
end
for n = fieldnames(all)'
    v = all.(n{1});
    save('-ascii', '-double', ['/work/out/supplied_pe_' n{1} '.txt'], 'v');  % the names that jk_run_all.m writes
end
