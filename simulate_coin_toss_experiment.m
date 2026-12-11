function [results, sim_info] = simulate_coin_toss_experiment(varargin)
%SIMULATE_COIN_TOSS_EXPERIMENT Coin Toss Simulation (Problem 2, Final v6).
%   [results, sim_info] = SIMULATE_COIN_TOSS_EXPERIMENT() executes Parts
%   (a)-(e) with default parameters: n_values = [10, 100, 1000, 10000],
%   PFair = 0.5, PBiased = 0.7, NumExperiments = 100000, Seed = 42.
%
%   [results, sim_info] = SIMULATE_COIN_TOSS_EXPERIMENT(n_values, Name, Value)
%   supports optional positional n_values and Name-Value pairs:
%     n_values          - Vector of positive integers <= flintmax
%                         (default: [10, 100, 1000, 10000])
%     'PFair'           - Fair coin Head probability in [0, 1] (default: 0.5)
%     'PBiased'         - Biased coin Head probability in [0, 1] (default: 0.7)
%     'NumExperiments'  - Part (c) Monte Carlo trials M (default: 100000)
%     'Seed'            - Integer in [0, 2^32-1], 'shuffle', or [] to use
%                         the global RNG stream unchanged (default: 42)
%     'PlotConvergence' - Logical or 0/1 flag for Part (e) plot (default: true)
%     'Verbose'         - Logical or 0/1 flag for console output (default: true)
%
%   Note: Parts (a), (b), (d), and (e) evaluate checkpoints along a single
%   growing sequence (nested prefixes) to reflect Law of Large Numbers
%   pathwise convergence. Part (c) uses O(M) exact inverse-CDF geometric
%   waiting-time sampling (mathematically equivalent to M independent n-toss
%   experiments). Compatible with MATLAB R2016b-R2025b (no toolboxes needed).

    t_start = tic;

    % 1. Parse and defensively validate inputs
    cfg = parse_inputs(varargin{:});

    % 2. Create isolated RandStream (never mutates global RNG on seeded/shuffle)
    [stream, seed_used, alg_used] = create_rng_stream(cfg.seed);

    % 3. Preallocate per-coin struct array
    num_coins = numel(cfg.p_values);
    template = struct( ...
        'label',            '', ...
        'p',                0, ...
        'n_values',         [], ...
        'n_H',              [], ...
        'n_T',              [], ...
        'rel_freq_H',       [], ...
        'rel_freq_T',       [], ...
        'abs_error_H',      [], ...
        'std_error_H',      [], ...
        'z_score_H',        [], ...
        'P_A_sim',          [], ...
        'P_A_theory',       [], ...
        'P_A_abs_err',      [], ...
        'P_A_se_sim',       [], ...
        'log10_P_Ac',       [], ...
        'plot_idx',         [], ...
        'running_freq_H',   [], ...
        'n_small',          [], ...
        'P_A_small_sim',    [], ...
        'P_A_small_theory', [] ...
    );
    coins = repmat(template, num_coins, 1);

    % 4. Run unified simulation for fair and biased coins
    for coin_idx = 1:num_coins
        coins(coin_idx) = simulate_coin( ...
            cfg.p_values(coin_idx), ...
            cfg.labels{coin_idx}, ...
            cfg, ...
            stream ...
        );
    end

    % 5. Build structured R2016b-safe MATLAB tables
    [freq_table, eventA_table, comparison_table] = build_tables(coins);

    results = struct( ...
        'cfg',              cfg, ...
        'coins',            coins, ...
        'freq_table',       freq_table, ...
        'eventA_table',     eventA_table, ...
        'comparison_table', comparison_table ...
    );

    % 6. Capture pure computational runtime BEFORE plotting / console I/O
    elapsed_sec = toc(t_start);

    % 7. Publication-grade Part (e) & Part (c) convergence figure
    if cfg.plot_convergence
        fig_handle = plot_convergence(results);
    else
        fig_handle = gobjects(0);
    end

    % 8. Assemble diagnostic sim_info struct
    max_abs_z = max(abs(results.freq_table.ZScore_H));
    sim_info = struct( ...
        'Seed',           seed_used, ...
        'Algorithm',      alg_used, ...
        'NValues',        cfg.n_values, ...
        'PFair',          cfg.p_fair, ...
        'PBiased',        cfg.p_biased, ...
        'NumExperiments', cfg.M, ...
        'MaxAbsZ',        max_abs_z, ...
        'Passed3Sigma',   logical(max_abs_z <= 3), ...
        'ElapsedSec',     elapsed_sec, ...
        'FigureHandle',   fig_handle ...
    );

    % 9. Optional console summary
    if cfg.verbose
        fprintf('\n=== Parts (a), (b), (d): Frequency & Binomial Error Table ===\n');
        disp(results.freq_table);

        fprintf('\n=== Part (c): Event A ("At Least One Head in n Tosses") Table ===\n');
        disp(results.eventA_table);

        fprintf('\n=== Part (d): Direct Fair (p = %.4g) vs. Biased (p = %.4g) Comparison ===\n', ...
            cfg.p_fair, cfg.p_biased);
        disp(results.comparison_table);

        fprintf('Compute time: %.4f s | Stream: %s (Seed: %u) | Max |Z|: %.3f (3-sigma: %d)\n', ...
            sim_info.ElapsedSec, sim_info.Algorithm, sim_info.Seed, ...
            sim_info.MaxAbsZ, sim_info.Passed3Sigma);
    end
end

function cfg = parse_inputs(varargin)
%PARSE_INPUTS Validates optional positional and Name-Value arguments.

    ip = inputParser;
    ip.FunctionName = 'simulate_coin_toss_experiment';

    addOptional(ip, 'n_values', [10, 100, 1000, 10000], @is_valid_n_values);
    addParameter(ip, 'PFair',           0.5,    @is_valid_prob);
    addParameter(ip, 'PBiased',         0.7,    @is_valid_prob);
    addParameter(ip, 'NumExperiments',  100000, @is_valid_pos_int);
    addParameter(ip, 'Seed',            42,     @is_valid_seed);
    addParameter(ip, 'PlotConvergence', true,   @is_valid_flag);
    addParameter(ip, 'Verbose',         true,   @is_valid_flag);

    parse(ip, varargin{:});

    p_fair   = double(ip.Results.PFair);
    p_biased = double(ip.Results.PBiased);

    cfg.n_values         = unique(double(ip.Results.n_values(:)), 'sorted');
    cfg.p_fair           = p_fair;
    cfg.p_biased         = p_biased;
    cfg.p_values         = [p_fair, p_biased];
    % Distinct prefixes prevent categorical collapse even if PFair == PBiased
    cfg.labels           = { ...
        sprintf('Fair Coin (p = %.4g)', p_fair), ...
        sprintf('Biased Coin (p = %.4g)', p_biased) ...
    };
    cfg.M                = double(ip.Results.NumExperiments);
    cfg.seed             = ip.Results.Seed;
    cfg.plot_convergence = logical(ip.Results.PlotConvergence);
    cfg.verbose          = logical(ip.Results.Verbose);
end

function tf = is_valid_n_values(x)
%IS_VALID_N_VALUES Non-throwing validator for optional positional n_values.
    tf = isnumeric(x) && isvector(x) && ~isempty(x) && ...
         isreal(x) && all(isfinite(x)) && ...
         all(x >= 1) && all(x <= flintmax) && all(double(x) <= flintmax) && ...
         (isinteger(x) || all(floor(x) == x));
end

function tf = is_valid_prob(x)
%IS_VALID_PROB Non-throwing validator for probabilities in [0, 1].
    tf = isnumeric(x) && isscalar(x) && isreal(x) && ...
         isfinite(x) && x >= 0 && x <= 1;
end

function tf = is_valid_pos_int(x)
%IS_VALID_POS_INT Non-throwing validator for positive scalar integer <= flintmax.
    tf = isnumeric(x) && isscalar(x) && isreal(x) && ...
         isfinite(x) && x >= 1 && x <= flintmax && double(x) <= flintmax && ...
         (isinteger(x) || floor(x) == x);
end

function tf = is_valid_seed(x)
%IS_VALID_SEED Non-throwing validator for Seed (uint32-range, 'shuffle', or []).
    if isnumeric(x) && isempty(x)
        tf = true;
    elseif isnumeric(x) && isscalar(x) && isreal(x) && isfinite(x) && ...
           x >= 0 && x <= (2^32 - 1) && double(x) <= (2^32 - 1) && ...
           (isinteger(x) || floor(x) == x)
        tf = true;
    elseif ischar(x) && isrow(x) && strcmpi(x, 'shuffle')
        tf = true;
    elseif isa(x, 'string') && isscalar(x) && ~ismissing(x) && strcmpi(char(x), 'shuffle')
        tf = true;
    else
        tf = false;
    end
end

function tf = is_valid_flag(x)
%IS_VALID_FLAG Non-throwing validator for logical or 0/1 numeric scalar.
    tf = isscalar(x) && (islogical(x) || ...
         (isnumeric(x) && isreal(x) && isfinite(x) && (x == 0 || x == 1)));
end

function [stream, seed_used, alg_used] = create_rng_stream(seed_in)
%CREATE_RNG_STREAM Creates an isolated RandStream or returns global stream.
    if isnumeric(seed_in) && isempty(seed_in)
        stream = RandStream.getGlobalStream();
    elseif ischar(seed_in) || isa(seed_in, 'string')
        stream = RandStream('mt19937ar', 'Seed', 'shuffle');
    else
        stream = RandStream('mt19937ar', 'Seed', double(seed_in));
    end
    seed_used = stream.Seed;
    alg_used  = stream.Type;
end

function res = simulate_coin(p, label, cfg, stream)
%SIMULATE_COIN Executes Parts (a)-(c) & Part (e) prep with optimal memory.

    n_col = cfg.n_values;
    n_max = n_col(end);
    num_n = numel(n_col);

    res.label    = label;
    res.p        = p;
    res.n_values = n_col;

    % ---------------------------------------------------------------------
    % Parts (a) & (b): Single-pass logical draw (1 byte/element) with
    % memory-optimal branching when PlotConvergence is false
    % ---------------------------------------------------------------------
    heads = rand(stream, n_max, 1) < p;

    if cfg.plot_convergence
        cum_heads = cumsum(heads, 1);
        n_H       = cum_heads(n_col);

        % Downsample onto log-spaced grid (~1000 points) unioned with n_col
        if n_max <= 1000
            idx_grid = (1:n_max)';
        else
            raw_grid = unique(round(logspace(0, log10(n_max), 1000))');
            raw_grid = min(max(raw_grid, 1), n_max);
            idx_grid = unique([raw_grid; n_col], 'sorted');
        end
        res.plot_idx       = idx_grid;
        res.running_freq_H = cum_heads(idx_grid) ./ idx_grid;
    else
        % Avoid allocating 16 * n_max bytes for cum_heads & running_freq_H
        n_H         = zeros(num_n, 1);
        running_sum = 0;
        seg_start   = 1;
        for k_idx = 1:num_n
            seg_end     = n_col(k_idx);
            running_sum = running_sum + sum(heads(seg_start:seg_end));
            n_H(k_idx)  = running_sum;
            seg_start   = seg_end + 1;
        end
        res.plot_idx       = [];
        res.running_freq_H = [];
    end

    n_T        = n_col - n_H;
    rel_freq_H = n_H ./ n_col;
    rel_freq_T = n_T ./ n_col;

    % Binomial statistical error diagnostics
    abs_error_H = abs(rel_freq_H - p);
    std_error_H = sqrt(p * (1 - p) ./ n_col);
    if p == 0 || p == 1
        z_score_H = zeros(num_n, 1);
    else
        z_score_H = (rel_freq_H - p) ./ std_error_H;
    end

    res.n_H         = n_H;
    res.n_T         = n_T;
    res.rel_freq_H  = rel_freq_H;
    res.rel_freq_T  = rel_freq_T;
    res.abs_error_H = abs_error_H;
    res.std_error_H = std_error_H;
    res.z_score_H   = z_score_H;

    % ---------------------------------------------------------------------
    % Part (c): O(M) exact geometric waiting-time sampling for Event A
    % ---------------------------------------------------------------------
    M = cfg.M;

    if p == 0
        first_head = inf(M, 1);
        P_A_theory = zeros(num_n, 1);
        P_Ac       = ones(num_n, 1);
        log10_P_Ac = zeros(num_n, 1);
    elseif p == 1
        first_head = ones(M, 1);
        P_A_theory = ones(num_n, 1);
        P_Ac       = zeros(num_n, 1);
        log10_P_Ac = -inf(num_n, 1);
    else
        log_q      = log1p(-p);
        % log1p(-rand) avoids precision loss near u = 1 and log(0) = -Inf
        first_head = floor(log1p(-rand(stream, M, 1)) ./ log_q) + 1;
        P_A_theory = -expm1(n_col .* log_q);
        P_Ac       = exp(n_col .* log_q);
        log10_P_Ac = n_col .* (log_q / log(10));
    end

    % Loop over num_n keeps peak temporary memory at O(M) instead of O(M*num_n)
    P_A_sim = zeros(num_n, 1);
    for k_idx = 1:num_n
        P_A_sim(k_idx) = mean(first_head <= n_col(k_idx));
    end

    res.P_A_sim     = P_A_sim;
    res.P_A_theory  = P_A_theory;
    res.P_A_abs_err = abs(P_A_sim - P_A_theory);
    res.P_A_se_sim  = sqrt(P_A_theory .* P_Ac ./ M);
    res.log10_P_Ac  = log10_P_Ac;

    % Small-n sweep for Part (c) subplot using the SAME first_head (0 extra RNG)
    if cfg.plot_convergence
        n_small = (1:15)';
        P_A_small_sim = zeros(numel(n_small), 1);
        for s_idx = 1:numel(n_small)
            P_A_small_sim(s_idx) = mean(first_head <= n_small(s_idx));
        end

        if p == 0
            P_A_small_theory = zeros(size(n_small));
        elseif p == 1
            P_A_small_theory = ones(size(n_small));
        else
            P_A_small_theory = -expm1(n_small .* log1p(-p));
        end

        res.n_small          = n_small;
        res.P_A_small_sim    = P_A_small_sim;
        res.P_A_small_theory = P_A_small_theory;
    else
        res.n_small          = [];
        res.P_A_small_sim    = [];
        res.P_A_small_theory = [];
    end
end

function [freq_table, eventA_table, comparison_table] = build_tables(coins)
%BUILD_TABLES Builds R2016b-safe MATLAB tables from per-coin struct array.

    num_coins  = numel(coins);
    num_n      = numel(coins(1).n_values);
    total_rows = num_coins * num_n;

    coin_col       = cell(total_rows, 1);
    p_col          = zeros(total_rows, 1);
    n_col          = zeros(total_rows, 1);
    heads_col      = zeros(total_rows, 1);
    tails_col      = zeros(total_rows, 1);
    rel_freq_H_col = zeros(total_rows, 1);
    rel_freq_T_col = zeros(total_rows, 1);
    abs_err_H_col  = zeros(total_rows, 1);
    std_err_H_col  = zeros(total_rows, 1);
    z_score_H_col  = zeros(total_rows, 1);

    P_A_sim_col    = zeros(total_rows, 1);
    P_A_th_col     = zeros(total_rows, 1);
    P_A_err_col    = zeros(total_rows, 1);
    P_A_se_col     = zeros(total_rows, 1);
    log10_P_Ac_col = zeros(total_rows, 1);

    for coin_idx = 1:num_coins
        r        = coins(coin_idx);
        row_span = (coin_idx - 1) * num_n + (1:num_n);

        coin_col(row_span)       = repmat({r.label}, num_n, 1);
        p_col(row_span)          = r.p;
        n_col(row_span)          = r.n_values;
        heads_col(row_span)      = r.n_H;
        tails_col(row_span)      = r.n_T;
        rel_freq_H_col(row_span) = r.rel_freq_H;
        rel_freq_T_col(row_span) = r.rel_freq_T;
        abs_err_H_col(row_span)  = r.abs_error_H;
        std_err_H_col(row_span)  = r.std_error_H;
        z_score_H_col(row_span)  = r.z_score_H;

        P_A_sim_col(row_span)    = r.P_A_sim;
        P_A_th_col(row_span)     = r.P_A_theory;
        P_A_err_col(row_span)    = r.P_A_abs_err;
        P_A_se_col(row_span)     = r.P_A_se_sim;
        log10_P_Ac_col(row_span) = r.log10_P_Ac;
    end

    % Explicit category order preserves Fair before Biased
    coin_cat = categorical(cellstr(coin_col), {coins.label});

    freq_table = table( ...
        coin_cat, p_col, n_col, heads_col, tails_col, ...
        rel_freq_H_col, rel_freq_T_col, abs_err_H_col, std_err_H_col, z_score_H_col, ...
        'VariableNames', { ...
            'Coin', 'p', 'n', 'Heads', 'Tails', ...
            'RelFreq_H', 'RelFreq_T', 'AbsError_H', 'StdError_H', 'ZScore_H'} ...
    );

    eventA_table = table( ...
        coin_cat, p_col, n_col, P_A_sim_col, P_A_th_col, ...
        P_A_err_col, P_A_se_col, log10_P_Ac_col, ...
        'VariableNames', { ...
            'Coin', 'p', 'n', 'P_A_Sim', 'P_A_Theory', ...
            'AbsError', 'SE_Sim', 'Log10_P_Ac'} ...
    );

    fair   = coins(1);
    biased = coins(2);
    comparison_table = table( ...
        fair.n_values, ...
        fair.rel_freq_H, ...
        biased.rel_freq_H, ...
        biased.rel_freq_H - fair.rel_freq_H, ...
        fair.P_A_sim, ...
        biased.P_A_sim, ...
        fair.P_A_theory, ...
        biased.P_A_theory, ...
        'VariableNames', { ...
            'n', 'Fair_RelFreq_H', 'Biased_RelFreq_H', 'Delta_RelFreq_H', ...
            'Fair_P_A_Sim', 'Biased_P_A_Sim', 'Fair_P_A_Theory', 'Biased_P_A_Theory'} ...
    );
end

function fig = plot_convergence(results)
%PLOT_CONVERGENCE Publication-grade Part (e) & Part (c) 2-panel figure.
%   Uses R2016b-compatible graphics primitives (subplot, plot, fill).

    colors = [ ...
        0.0000, 0.4470, 0.7410;  % Fair coin (blue)
        0.8500, 0.3250, 0.0980   % Biased coin (vermilion)
    ];

    fig = figure( ...
        'Name',        'Coin Toss Simulation: Convergence & Event A Probability', ...
        'NumberTitle', 'off', ...
        'Color',       'w', ...
        'Position',    [100, 80, 920, 740] ...
    );

    coins = results.coins;
    n_max = results.cfg.n_values(end);

    % =====================================================================
    % Top Panel: Part (e) — Law of Large Numbers (Running Frequency vs. n)
    % =====================================================================
    ax1 = subplot(2, 1, 1, 'Parent', fig);
    hold(ax1, 'on');
    set(ax1, 'XScale', 'log');

    if n_max == 1
        x_limits = [0.8, 1.2];
    else
        x_limits = [1, n_max];
    end

    for coin_idx = 1:numel(coins)
        r        = coins(coin_idx);
        col      = colors(coin_idx, :);
        idx_grid = r.plot_idx;

        % Shaded 95% theoretical binomial confidence band (guarded for n_max == 1)
        has_band = (numel(idx_grid) >= 2) && (r.p > 0) && (r.p < 1);
        if has_band
            se_grid  = sqrt(r.p * (1 - r.p) ./ idx_grid);
            ci_upper = min(1, r.p + 1.96 * se_grid);
            ci_lower = max(0, r.p - 1.96 * se_grid);
            fill(ax1, ...
                [idx_grid; flipud(idx_grid)], ...
                [ci_upper; flipud(ci_lower)], ...
                col, 'FaceAlpha', 0.14, 'EdgeColor', 'none', ...
                'HandleVisibility', 'off');
        end

        % Dashed theoretical probability reference line
        plot(ax1, x_limits, [r.p, r.p], '--', ...
            'Color', col, 'LineWidth', 1.2, ...
            'DisplayName', sprintf('Theoretical p = %.4g', r.p));

        % Running relative frequency trajectory
        plot(ax1, idx_grid, r.running_freq_H, '-', ...
            'Color', col, 'LineWidth', 1.4, ...
            'DisplayName', sprintf('%s (Running Freq)', r.label));

        % Checkpoint markers at n_values
        plot(ax1, r.n_values, r.rel_freq_H, 'o', ...
            'Color', col, 'MarkerFaceColor', col, ...
            'MarkerEdgeColor', 'w', 'MarkerSize', 6.5, ...
            'LineWidth', 0.9, 'HandleVisibility', 'off');
    end

    hold(ax1, 'off');
    xlim(ax1, x_limits);
    ylim(ax1, [0, 1]);
    grid(ax1, 'on');
    box(ax1, 'on');
    set(ax1, 'FontSize', 10, 'LineWidth', 0.8);
    xlabel(ax1, 'Number of Tosses (n, log scale)');
    ylabel(ax1, 'Relative Frequency of Heads');
    title(ax1, 'Part (e): Law of Large Numbers — Relative Frequency of Heads (with 95% CI Bands)');
    legend(ax1, 'Location', 'southeast');

    % =====================================================================
    % Bottom Panel: Part (c) — Event A: P(at least one Head in n tosses)
    % =====================================================================
    ax2 = subplot(2, 1, 2, 'Parent', fig);
    hold(ax2, 'on');

    y_min_seen = 1;
    for coin_idx = 1:numel(coins)
        r   = coins(coin_idx);
        col = colors(coin_idx, :);

        % Theoretical P(A) = 1 - (1 - p)^n curve
        plot(ax2, r.n_small, r.P_A_small_theory, '-', ...
            'Color', col, 'LineWidth', 1.7, ...
            'DisplayName', sprintf('%s Theory: 1 - (1 - p)^n', r.label));

        % Monte Carlo simulated points
        plot(ax2, r.n_small, r.P_A_small_sim, 'o', ...
            'Color', col, 'MarkerFaceColor', 'w', ...
            'MarkerSize', 5.5, 'LineWidth', 1.2, ...
            'DisplayName', sprintf('%s Sim (M = %d)', r.label, results.cfg.M));

        y_min_seen = min([y_min_seen; r.P_A_small_theory; r.P_A_small_sim]);
    end

    y_lo = max(0, min(0.4, y_min_seen - 0.05));
    y_hi = 1.04;

    % Highlight n = 10 checkpoint
    plot(ax2, [10, 10], [y_lo, y_hi], ':', ...
        'Color', [0.35, 0.35, 0.35], 'LineWidth', 1.2, ...
        'HandleVisibility', 'off');

    for coin_idx = 1:numel(coins)
        r   = coins(coin_idx);
        col = colors(coin_idx, :);
        plot(ax2, 10, r.P_A_small_sim(10), 'd', ...
            'Color', col, 'MarkerFaceColor', col, ...
            'MarkerEdgeColor', 'k', 'MarkerSize', 7.5, ...
            'HandleVisibility', 'off');
    end

    text(ax2, 10.25, y_lo + 0.14 * (y_hi - y_lo), ...
        sprintf('n = 10:\nFair P(A) = %.5f\nBiased P(A) = %.5f', ...
        coins(1).P_A_small_sim(10), coins(2).P_A_small_sim(10)), ...
        'FontSize', 9, 'BackgroundColor', [0.98, 0.98, 0.98], ...
        'EdgeColor', [0.7, 0.7, 0.7], 'Margin', 4);

    hold(ax2, 'off');
    xlim(ax2, [1, 15]);
    ylim(ax2, [y_lo, y_hi]);
    set(ax2, 'XTick', 1:15, 'FontSize', 10, 'LineWidth', 0.8);
    grid(ax2, 'on');
    box(ax2, 'on');
    xlabel(ax2, 'Number of Consecutive Tosses (n)');
    ylabel(ax2, 'P(A) = P(At Least One Head)');
    title(ax2, 'Part (c): Convergence of P(A) = 1 - (1 - p)^n (Simulated vs. Theoretical, n = 1..15)');
    legend(ax2, 'Location', 'southeast');
end
