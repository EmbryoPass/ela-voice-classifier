function interfaz_ELA()


  close all; clc;

  ARCHIVO_RED = 'red_ELA8282.mat';     % <-- red de la ANN que se usa

  % 1) DATOS
  datos = dlmread('caracteristicas_ELA.csv', ',', 1, 1);
  y   = datos(:, 1);                   % 1 = ELA, 0 = Sano
  tr  = datos(:, 2) == 1;              % 1 = entrenamiento, 0 = prueba
  te  = ~tr;
  raw = datos(:, 4:9);                 % 6 caracteristicas sin logaritmo
  X   = raw;  X(:, 1:3) = log(raw(:, 1:3));   % ln en Desv.F0 voc, Desv.F0 sil y Jitter
  ids = leer_ids('caracteristicas_ELA.csv');
  N   = numel(y);

  nombres = {'ln Desv. F0 vocales', 'ln Desv. F0 sílabas', 'ln Jitter vocales', ...
             'HNR vocales', 'Duración vocal', 'Irregularidad sílabas'};
  nombres_raw = {'Desv. F0 vocales (Hz)', 'Desv. F0 sílabas (Hz)', 'Jitter vocales', ...
                 'HNR vocales (dB)', 'Duración vocal (s)', 'Irregularidad sílabas'};


  % 2) MODELOS (llamando a los archivos del proyecto)
  % --- Bayes: se corre bayes_vocales.m y se toman su modelo y su P(ELA)
  evalin('base', 'bayes_vocales');
  mB = evalin('base', 'modelo');                 % media y varianza de cada clase
  eB = evalin('base', 'ev');                     % evaluacion de las 100 personas
  close all;                                     % cierra la ventana del Bayes
  bayes.media = mB.media;  bayes.var = mB.varianza;
  pB = eB.prob_ela(:);

  % --- SVM: se corre svm_ela.m sin ventana; entrena y guarda coeficientes_svm.csv
  svm_ela('prueba');
  svm = leer_svm('coeficientes_svm.csv', X, ids, tr);
  pS = 1 ./ (1 + exp(-svm.a * svm.res));         % Platt

  % --- ANN: red guardada por Entrenamiento_ANN_ELA.m (mismo calculo que Prueba_ANN_ELA.m)
  S = load(ARCHIVO_RED);  red = S.red;
  [pA, actOcultas] = prob_ann(X, red);

  % --- Voto suave ponderado: pesos = F1 de ENTRENAMIENTO de cada modelo
  f1tr = zeros(1, 3);  P3 = [pB, pS, pA];
  for k = 1:3, [~, ~, ~, f1tr(k)] = metricas(P3(:, k) > 0.5, y, tr); end
  pesos = f1tr / sum(f1tr);
  pW = P3 * pesos';

  modelos = {'Bayes ingenuo', 'SVM', 'ANN', 'Voto suave ponderado'};
  probs   = [pB, pS, pA, pW];

  printf('Modelos listos. Pesos del voto ponderado (F1 de entrenamiento):\n');
  printf('  Bayes %.3f   SVM %.3f   ANN %.3f\n', pesos);
  for k = 1:4
    [pre, ex, rec, F] = metricas(probs(:, k) > 0.5, y, te);
    printf('%-22s PRUEBA  Prec %.1f%%  Exac %.1f%%  Recall %.1f%%  F1 %.1f%%\n', modelos{k}, 100*[pre ex rec F]);
  end

  % ===================================================================
  % 3) VENTANA
  % ===================================================================
  fondo  = [0.98 0.96 0.97];  blanco = [1 1 1];  texto = [0.30 0.28 0.40];
  gris   = [0.78 0.78 0.82];
  cSano  = [0.64 0.87 0.70];  cSanoT = [0.33 0.66 0.45];
  cELA   = [0.97 0.68 0.82];  cELAT  = [0.90 0.42 0.64];

  fig = figure('name', 'Detección de ELA por la voz - 3 modelos', 'numbertitle', 'off', ...
               'menubar', 'none', 'color', fondo, 'units', 'normalized', 'position', [0 0.04 1 0.92]);

  % encabezado
  enc = uipanel('parent', fig, 'units', 'normalized', 'position', [0 0.945 1 0.055], ...
                'backgroundcolor', gris, 'bordertype', 'none');
  uicontrol('parent', enc, 'style', 'text', 'string', 'Detección de ELA por la voz', 'units', 'normalized', ...
            'position', [0 0.42 1 0.55], 'fontsize', 16, 'fontweight', 'bold', ...
            'backgroundcolor', gris, 'foregroundcolor', texto);
  uicontrol('parent', enc, 'style', 'text', 'units', 'normalized', 'position', [0 0.03 1 0.38], ...
            'string', 'Sano vs ELA con habla afectada  -  base VOC-ALS  -  Bayes ingenuo, SVM y ANN con voto suave ponderado', ...
            'fontsize', 9, 'backgroundcolor', gris, 'foregroundcolor', [0.35 0.33 0.45]);

  % ---------- panel izquierdo: lista de pacientes
  pl = uipanel('parent', fig, 'title', 'Pacientes', 'units', 'normalized', 'position', [0.006 0.015 0.115 0.92], ...
               'backgroundcolor', blanco, 'fontsize', 11, 'fontweight', 'bold', 'foregroundcolor', texto);
  etiq = cell(N, 1);
  for i = 1:N
    if y(i) == 1, cl = 'ELA'; else, cl = 'Sano'; end
    if tr(i), cj = 'entren.'; else, cj = 'prueba'; end
    etiq{i} = sprintf('%s  (%s, %s)', ids{i}, cl, cj);
  end
  primero = find(te, 1);
  h.lista = uicontrol('parent', pl, 'style', 'listbox', 'string', etiq, 'value', primero, ...
            'units', 'normalized', 'position', [0.04 0.06 0.92 0.92], 'fontsize', 10, ...
            'backgroundcolor', [0.98 0.97 1], 'foregroundcolor', texto, 'callback', @cb_paciente);
  uicontrol('parent', pl, 'style', 'text', 'units', 'normalized', 'position', [0.02 0.005 0.96 0.045], ...
            'string', sprintf('Entren.: %d  -  Prueba: %d', sum(tr), sum(te)), 'fontsize', 8, ...
            'backgroundcolor', blanco, 'foregroundcolor', [0.55 0.52 0.64]);

  % =================== ZONA "ANALISIS DEL PACIENTE" ===================
  zp = uipanel('parent', fig, 'title', 'Análisis del paciente', 'units', 'normalized', 'position', [0.127 0.015 0.475 0.92], ...
               'backgroundcolor', fondo, 'fontsize', 12, 'fontweight', 'bold', 'foregroundcolor', texto);

  % ---------- 1) caracteristicas
  pt = uipanel('parent', zp, 'title', '1. Características acústicas', 'units', 'normalized', ...
               'position', [0.015 0.765 0.97 0.225], 'backgroundcolor', blanco, 'fontsize', 10, ...
               'fontweight', 'bold', 'foregroundcolor', texto);
  h.tabla = uitable('parent', pt, 'units', 'normalized', 'position', [0.01 0.03 0.98 0.94], ...
            'rowname', nombres_raw, 'columnname', {'Valor', 'Valor usado (ln)', 'Promedio Sano', 'Promedio ELA'}, ...
            'data', repmat({'-'}, 6, 4), 'fontsize', 9, 'columnwidth', {110, 120, 115, 115});

  % ---------- 2) clasificacion por modelo -> decision final
  uicontrol('parent', zp, 'style', 'text', 'string', '2. Clasificación por modelo y decisión final', 'units', 'normalized', ...
            'position', [0.015 0.722 0.97 0.03], 'fontsize', 10, 'fontweight', 'bold', 'horizontalalignment', 'left', ...
            'backgroundcolor', fondo, 'foregroundcolor', texto);
  for k = 1:3
    x0 = 0.015 + (k-1)*0.2;
    h.card(k) = uipanel('parent', zp, 'title', modelos{k}, 'units', 'normalized', ...
                'position', [x0 0.49 0.19 0.23], 'backgroundcolor', blanco, 'fontsize', 9, ...
                'fontweight', 'bold', 'foregroundcolor', texto);
    h.cardRes(k) = uicontrol('parent', h.card(k), 'style', 'text', 'string', '---', 'units', 'normalized', ...
                'position', [0.03 0.62 0.94 0.30], 'fontsize', 18, 'fontweight', 'bold', ...
                'backgroundcolor', blanco, 'foregroundcolor', texto);
    h.cardProb(k) = uicontrol('parent', h.card(k), 'style', 'text', 'string', '', 'units', 'normalized', ...
                'position', [0.03 0.47 0.94 0.13], 'fontsize', 9, 'backgroundcolor', blanco, ...
                'foregroundcolor', [0.45 0.43 0.55]);
    h.cardAx(k) = axes('parent', h.card(k), 'position', [0.08 0.29 0.84 0.15]);
    uicontrol('parent', h.card(k), 'style', 'pushbutton', 'string', 'Ver gráfica', 'units', 'normalized', ...
              'position', [0.15 0.04 0.70 0.19], 'fontsize', 9, 'backgroundcolor', [0.93 0.91 0.98], ...
              'foregroundcolor', texto, 'callback', {@cb_ver, k + 1});
  end
  uicontrol('parent', zp, 'style', 'text', 'string', '→', 'units', 'normalized', ...
            'position', [0.607 0.575 0.03 0.06], 'fontsize', 20, 'fontweight', 'bold', ...
            'backgroundcolor', fondo, 'foregroundcolor', texto);
  pv = uipanel('parent', zp, 'title', 'Decisión final (voto ponderado)', 'units', 'normalized', ...
               'position', [0.64 0.49 0.345 0.23], 'backgroundcolor', blanco, 'fontsize', 9, ...
               'fontweight', 'bold', 'foregroundcolor', texto, 'highlightcolor', cELAT, 'bordertype', 'line', 'borderwidth', 2);
  h.votoRes = uicontrol('parent', pv, 'style', 'text', 'string', '---', 'units', 'normalized', ...
              'position', [0.02 0.58 0.96 0.38], 'fontsize', 28, 'fontweight', 'bold', ...
              'backgroundcolor', blanco, 'foregroundcolor', texto);
  h.votoProb = uicontrol('parent', pv, 'style', 'text', 'string', '', 'units', 'normalized', ...
              'position', [0.02 0.42 0.96 0.14], 'fontsize', 10, 'backgroundcolor', blanco, ...
              'foregroundcolor', [0.45 0.43 0.55]);
  h.votoAcierto = uicontrol('parent', pv, 'style', 'text', 'string', '', 'units', 'normalized', ...
              'position', [0.02 0.22 0.96 0.17], 'fontsize', 12, 'fontweight', 'bold', ...
              'backgroundcolor', blanco, 'foregroundcolor', texto);
  h.votoReal = uicontrol('parent', pv, 'style', 'text', 'string', '', 'units', 'normalized', ...
              'position', [0.02 0.04 0.96 0.15], 'fontsize', 9, 'backgroundcolor', blanco, ...
              'foregroundcolor', [0.50 0.48 0.58]);

  % ---------- 3) interpretacion grafica
  pg = uipanel('parent', zp, 'title', '3. Interpretación gráfica', 'units', 'normalized', ...
               'position', [0.015 0.012 0.97 0.46], 'backgroundcolor', blanco, 'fontsize', 10, ...
               'fontweight', 'bold', 'foregroundcolor', texto);
  uicontrol('parent', pg, 'style', 'text', 'string', 'Ver:', 'units', 'normalized', ...
            'position', [0.01 0.90 0.06 0.07], 'fontsize', 10, 'backgroundcolor', blanco, 'foregroundcolor', texto);
  h.selGraf = uicontrol('parent', pg, 'style', 'popupmenu', 'string', {'Votación', 'Bayes ingenuo', 'SVM (3 pivotes)', 'ANN'}, ...
            'value', 1, 'units', 'normalized', 'position', [0.07 0.90 0.30 0.08], 'fontsize', 10, ...
            'backgroundcolor', [0.98 0.97 1], 'foregroundcolor', texto, 'callback', @cb_grafica);
  h.selCarac = uicontrol('parent', pg, 'style', 'popupmenu', 'string', nombres, 'value', 2, ...
            'units', 'normalized', 'position', [0.42 0.90 0.34 0.08], 'fontsize', 9, ...
            'backgroundcolor', [0.98 0.97 1], 'foregroundcolor', texto, 'callback', @cb_grafica, 'visible', 'off');
  h.axG = axes('parent', pg, 'position', [0.10 0.13 0.86 0.66]);

  % =================== ZONA "EVALUACION DEL DESEMPENO" ===================
  pr = uipanel('parent', fig, 'title', 'Evaluación del desempeño', 'units', 'normalized', ...
               'position', [0.607 0.015 0.388 0.92], 'backgroundcolor', blanco, 'fontsize', 12, ...
               'fontweight', 'bold', 'foregroundcolor', texto);
  uicontrol('parent', pr, 'style', 'text', 'string', 'Modelo:', 'units', 'normalized', ...
            'position', [0.02 0.935 0.13 0.04], 'fontsize', 10, 'backgroundcolor', blanco, 'foregroundcolor', texto);
  h.selModelo = uicontrol('parent', pr, 'style', 'popupmenu', 'string', modelos, 'value', 4, ...
            'units', 'normalized', 'position', [0.15 0.935 0.50 0.045], 'fontsize', 10, ...
            'backgroundcolor', [0.98 0.97 1], 'foregroundcolor', texto, 'callback', @cb_evaluacion);
  % matrices de confusion: prueba (izquierda) y entrenamiento (derecha)
  h.axCMp = axes('parent', pr, 'position', [0.10 0.53 0.36 0.34]);
  h.axCMe = axes('parent', pr, 'position', [0.60 0.53 0.36 0.34]);
  % tablas comparativas: una para prueba y otra para entrenamiento
  uicontrol('parent', pr, 'style', 'text', 'string', 'Comparación de modelos', 'units', 'normalized', ...
            'position', [0.03 0.41 0.94 0.035], 'fontsize', 11, 'fontweight', 'bold', ...
            'backgroundcolor', blanco, 'foregroundcolor', texto);
  uicontrol('parent', pr, 'style', 'text', 'string', sprintf('Conjunto de prueba  (n = %d)', sum(te)), 'units', 'normalized', ...
            'position', [0.03 0.375 0.94 0.03], 'fontsize', 10, 'fontweight', 'bold', 'horizontalalignment', 'left', ...
            'backgroundcolor', blanco, 'foregroundcolor', cELAT);
  h.compP = uitable('parent', pr, 'units', 'normalized', 'position', [0.03 0.215 0.94 0.155], ...
           'rowname', modelos, 'columnname', {'Precisión', 'Exactitud', 'Exhaustividad', 'F1'}, ...
           'data', repmat({'-'}, 4, 4), 'fontsize', 9, 'columnwidth', {80, 80, 100, 65});
  uicontrol('parent', pr, 'style', 'text', 'string', sprintf('Conjunto de entrenamiento  (n = %d)', sum(tr)), 'units', 'normalized', ...
            'position', [0.03 0.18 0.94 0.03], 'fontsize', 10, 'fontweight', 'bold', 'horizontalalignment', 'left', ...
            'backgroundcolor', blanco, 'foregroundcolor', cSanoT);
  h.compE = uitable('parent', pr, 'units', 'normalized', 'position', [0.03 0.02 0.94 0.155], ...
           'rowname', modelos, 'columnname', {'Precisión', 'Exactitud', 'Exhaustividad', 'F1'}, ...
           'data', repmat({'-'}, 4, 4), 'fontsize', 9, 'columnwidth', {80, 80, 100, 65});

  actual = primero;
  actualizar_comparacion();
  cb_evaluacion();
  cb_paciente();

  % ===================================================================
  % 4) CALLBACKS
  % ===================================================================
  function cb_paciente(~, ~)
    actual = get(h.lista, 'value');
    i = actual;
    pM = [pB(i), pS(i), pA(i)];
    for k = 1:3
      pinta_tarjeta(k, pM(k));
    end
    % voto ponderado
    if pW(i) > 0.5, res = 'ELA'; col = cELAT; pr_ = pW(i); else, res = 'SANO'; col = cSanoT; pr_ = 1 - pW(i); end
    set(h.votoRes, 'string', res, 'foregroundcolor', col);
    set(h.votoProb, 'string', sprintf('con %.1f %% de probabilidad', 100*pr_));
    if y(i) == 1, real = 'ELA'; else, real = 'SANO'; end
    if strcmp(real, res)
      set(h.votoAcierto, 'string', '¿Acertó?  SÍ', 'foregroundcolor', [0.33 0.62 0.45]);
    else
      set(h.votoAcierto, 'string', '¿Acertó?  NO', 'foregroundcolor', [0.85 0.40 0.45]);
    end
    if tr(i), cj = 'entrenamiento'; else, cj = 'prueba'; end
    set(h.votoReal, 'string', sprintf('%s  -  real: %s  -  %s', ids{i}, real, cj));
    % tabla de caracteristicas
    t = cell(6, 4);
    for j = 1:6
      t{j, 1} = sprintf('%.5g', raw(i, j));
      t{j, 2} = sprintf('%.4f', X(i, j));
      t{j, 3} = sprintf('%.4f', bayes.media(1, j));
      t{j, 4} = sprintf('%.4f', bayes.media(2, j));
    end
    set(h.tabla, 'data', t);
    cb_grafica();
  end

  function pinta_tarjeta(k, p)
    if p > 0.5, res = 'ELA'; col = cELAT; else, res = 'SANO'; col = cSanoT; end
    set(h.cardRes(k), 'string', res, 'foregroundcolor', col);
    set(h.cardProb(k), 'string', sprintf('P(ELA) = %.1f %%', 100*p));
    ax = h.cardAx(k);  cla(ax);  hold(ax, 'on');
    rectangle('parent', ax, 'position', [0 0 100 1], 'facecolor', cSano, 'edgecolor', 'none');
    rectangle('parent', ax, 'position', [0 0 max(100*p, 0.01) 1], 'facecolor', cELA, 'edgecolor', 'none');
    plot(ax, [50 50], [0 1], 'k:', 'linewidth', 1);
    hold(ax, 'off');
    set(ax, 'xlim', [0 100], 'ylim', [0 1], 'xtick', [], 'ytick', [], 'box', 'on');
  end

  function cb_evaluacion(~, ~)
    k = get(h.selModelo, 'value');
    pred = probs(:, k) > 0.5;
    conj = {te, tr};  ejes = [h.axCMp, h.axCMe];
    noms = {sprintf('Prueba  (n = %d)', sum(te)), sprintf('Entrenamiento  (n = %d)', sum(tr))};
    for q = 1:2
      idx = conj{q};
      VP = sum(pred & y == 1 & idx);  FN = sum(~pred & y == 1 & idx);
      FP = sum(pred & y == 0 & idx);  VN = sum(~pred & y == 0 & idx);
      dibuja_cm(ejes(q), [VP FN; FP VN], noms{q});
    end
  end

  function cb_ver(~, ~, g)
    set(h.selGraf, 'value', g);
    cb_grafica();
  end

  function actualizar_comparacion()
    conj = {te, tr};  tablas = [h.compP, h.compE];
    for q = 1:2
      t = cell(4, 4);
      for k = 1:4
        [pre, ex, rec, F] = metricas(probs(:, k) > 0.5, y, conj{q});
        t(k, :) = {sprintf('%.1f %%', 100*pre), sprintf('%.1f %%', 100*ex), sprintf('%.1f %%', 100*rec), sprintf('%.1f %%', 100*F)};
      end
      set(tablas(q), 'data', t);
    end
  end

  function cb_grafica(~, ~)
    g = get(h.selGraf, 'value');
    ax = h.axG;
    try, legend(ax, 'off'); catch, end
    cla(ax, 'reset');  set(ax, 'parent', pg, 'position', [0.10 0.13 0.86 0.66]);
    set(h.selCarac, 'visible', 'off');
    i = actual;
    switch g
      case 1, grafica_voto(ax, i);
      case 2, grafica_bayes(ax, i);
      case 3, grafica_svm(ax, i);
      case 4, grafica_ann(ax, i);
    end
  end

  % ===================================================================
  % 5) GRAFICAS DE CADA MODELO
  % ===================================================================
  function grafica_bayes(ax, i)
    set(h.selCarac, 'visible', 'on');
    j = get(h.selCarac, 'value');
    mu = bayes.media(:, j);  sd = sqrt(bayes.var(:, j));
    xs = linspace(min([mu - 3.5*sd; X(i,j)]), max([mu + 3.5*sd; X(i,j)]), 300);
    hold(ax, 'on');
    g1 = 1 ./ sqrt(2*pi*sd(1)^2) * exp(-(xs - mu(1)).^2 / (2*sd(1)^2));
    g2 = 1 ./ sqrt(2*pi*sd(2)^2) * exp(-(xs - mu(2)).^2 / (2*sd(2)^2));
    plot(ax, xs, g1, 'color', cSanoT, 'linewidth', 3);
    plot(ax, xs, g2, 'color', cELAT, 'linewidth', 3);
    yl = max([g1 g2]) * 1.1;
    plot(ax, [X(i,j) X(i,j)], [0 yl], '--', 'color', [0.35 0.35 0.45], 'linewidth', 2);
    hold(ax, 'off');
    set(ax, 'xlim', [xs(1) xs(end)], 'ylim', [0 yl], 'box', 'on');
    xlabel(ax, nombres{j});  ylabel(ax, 'densidad');
    title(ax, 'Bayes: campanas de Gauss de cada clase');
    legend(ax, {'Sano', 'ELA', ids{i}}, 'location', 'northeast');
  end

  function grafica_svm(ax, i)
    hold(ax, 'on');
    f = svm.res;  o = svm.orto;
    xmin = min(min(f), -1.5) - 0.5;  xmax = max(max(f), 1.5) + 0.5;
    ymin = min(o) - 0.3;  ymax = max(o) + 0.3;
    patch(ax, [xmin 0 0 xmin], [ymin ymin ymax ymax], 0.75*[1 1 1] + 0.25*cSano, 'edgecolor', 'none');
    patch(ax, [0 xmax xmax 0], [ymin ymin ymax ymax], 0.75*[1 1 1] + 0.25*cELA, 'edgecolor', 'none');
    plot(ax, [0 0], [ymin ymax], '-', 'color', [0.55 0.35 0.45], 'linewidth', 2.5);
    plot(ax, [-1 -1], [ymin ymax], '--', 'color', [0.55 0.35 0.45]);
    plot(ax, [1 1], [ymin ymax], '--', 'color', [0.55 0.35 0.45]);
    a1 = plot(ax, f(tr & y==0), o(tr & y==0), 'o', 'markerfacecolor', cSano, 'markeredgecolor', [0.4 0.4 0.4], 'markersize', 5);
    a2 = plot(ax, f(tr & y==1), o(tr & y==1), 'o', 'markerfacecolor', cELA, 'markeredgecolor', [0.4 0.4 0.4], 'markersize', 5);
    a3 = plot(ax, f(te & y==0), o(te & y==0), '^', 'markerfacecolor', cSano, 'markeredgecolor', [0.2 0.2 0.2], 'markersize', 6);
    a4 = plot(ax, f(te & y==1), o(te & y==1), '^', 'markerfacecolor', cELA, 'markeredgecolor', [0.2 0.2 0.2], 'markersize', 6);
    a5 = plot(ax, f(svm.piv), o(svm.piv), 's', 'markersize', 11, 'markeredgecolor', texto, 'linewidth', 2);
    a6 = plot(ax, f(i), o(i), 'p', 'markersize', 16, 'markerfacecolor', texto, 'markeredgecolor', texto);
    hold(ax, 'off');
    set(ax, 'xlim', [xmin xmax], 'ylim', [ymin ymax], 'box', 'on');
    xlabel(ax, 'res = w·x + wb   (← Sano | ELA →)');  ylabel(ax, 'variación ortogonal');
    title(ax, {sprintf('SVM: frontera (res = 0) y márgenes (±1)  -  pivotes: %s, %s, %s', ...
          ids{svm.piv(1)}, ids{svm.piv(2)}, ids{svm.piv(3)}), ...
          sprintf('círculo = entrenamiento, triángulo = prueba, cuadro = pivote, estrella = %s', ids{i})});
  end

  function grafica_ann(ax, i)
    % arquitectura 6 -> 5 -> 2; color de las neuronas = activacion para este paciente
    hold(ax, 'on');
    nIn = size(red.W1, 2);  nH = size(red.W1, 1);  nOut = size(red.W2, 1);
    yIn = linspace(1, 0, nIn);  yH = linspace(0.9, 0.1, nH);  yOut = [0.65 0.35];
    mW = max(abs([red.W1(:); red.W2(:)]));
    for a = 1:nH
      for b = 1:nIn
        wv = red.W1(a, b);
        if wv > 0, cc = cELAT; else, cc = [0.45 0.60 0.85]; end
        plot(ax, [0 1], [yIn(b) yH(a)], '-', 'color', cc, 'linewidth', 0.3 + 3*abs(wv)/mW);
      end
      for b = 1:nOut
        wv = red.W2(b, a);
        if wv > 0, cc = cELAT; else, cc = [0.45 0.60 0.85]; end
        plot(ax, [1 2], [yH(a) yOut(b)], '-', 'color', cc, 'linewidth', 0.3 + 3*abs(wv)/mW);
      end
    end
    xn = ((red.ymax-red.ymin)*(X(i,:) - red.valMin))./(red.valMax - red.valMin) + red.ymin;
    act = actOcultas(:, i);
    for b = 1:nIn
      plot(ax, 0, yIn(b), 'o', 'markersize', 18, 'markerfacecolor', [1 1 1]*(1 - 0.6*min(max(xn(b),0),1)), 'markeredgecolor', texto);
      text(ax, -0.08, yIn(b), nombres{b}, 'horizontalalignment', 'right', 'fontsize', 8, 'color', texto);
    end
    for a = 1:nH
      gcol = 0.5 + 0.5*act(a);                               % tanh: -1 .. 1
      plot(ax, 1, yH(a), 'o', 'markersize', 18, 'markerfacecolor', [gcol 0.85 1-gcol*0.6], 'markeredgecolor', texto);
      text(ax, 1, yH(a) - 0.075, sprintf('%.2f', act(a)), 'horizontalalignment', 'center', 'fontsize', 7, 'color', texto);
    end
    pOut = [pA(i), 1 - pA(i)];  cOut = {cELA, cSano};  nOut_ = {'ELA', 'Sano'};
    for b = 1:nOut
      plot(ax, 2, yOut(b), 'o', 'markersize', 22, 'markerfacecolor', cOut{b}, 'markeredgecolor', texto);
      text(ax, 2.1, yOut(b), sprintf('%s  %.1f %%', nOut_{b}, 100*pOut(b)), 'fontsize', 10, 'fontweight', 'bold', 'color', texto);
    end
    text(ax, 0, 1.12, 'Entradas (6)', 'horizontalalignment', 'center', 'fontsize', 9, 'color', texto);
    text(ax, 1, 1.12, 'Capa oculta (tanh)', 'horizontalalignment', 'center', 'fontsize', 9, 'color', texto);
    text(ax, 2, 1.12, 'Salida (softmax)', 'horizontalalignment', 'center', 'fontsize', 9, 'color', texto);
    hold(ax, 'off');
    set(ax, 'xlim', [-0.95 2.75], 'ylim', [-0.12 1.2], 'xtick', [], 'ytick', [], 'box', 'off', 'xcolor', 'w', 'ycolor', 'w');
    title(ax, {'ANN: rosa = peso positivo, azul = negativo (grosor = tamaño del peso)', 'número bajo cada neurona oculta = su activación (tanh) para este paciente'});
  end

  function grafica_voto(ax, i)
    vals = 100*[pB(i), pS(i), pA(i), pW(i)];
    etq  = {'Bayes', 'SVM', 'ANN', 'Ponderado'};
    hold(ax, 'on');
    for k = 1:4
      if vals(k) > 50, cc = cELA; else, cc = cSano; end
      if k == 4, cc = cc*0.85; end
      rectangle('parent', ax, 'position', [0, 5-k-0.35, max(vals(k), 0.01), 0.7], 'facecolor', cc, 'edgecolor', 'none');
      txt = sprintf('%.1f %%', vals(k));
      if k <= 3, txt = sprintf('%s   (peso %.1f %%)', txt, 100*pesos(k)); end
      text(ax, min(vals(k) + 2, 60), 5-k, txt, 'fontsize', 10, 'fontweight', 'bold', 'color', texto);
    end
    plot(ax, [50 50], [0.4 4.6], 'k--', 'linewidth', 1.5);
    hold(ax, 'off');
    set(ax, 'xlim', [0 100], 'ylim', [0.4 4.6], 'ytick', 1:4, 'yticklabel', fliplr(etq), 'box', 'on');
    xlabel(ax, 'probabilidad de ELA (%)   -   más de 50 % = ELA');
    title(ax, sprintf('Votación para %s: cada modelo vota con su probabilidad, pesada por su F1 de entrenamiento', ids{i}));
  end

  function dibuja_cm(ax, CM, titulo)
    cla(ax);  hold(ax, 'on');
    for r = 1:2
      for c = 1:2
        if r == c, col = [0.80 0.93 0.84]; else, col = [0.98 0.84 0.88]; end
        rectangle('parent', ax, 'position', [c-1, 2-r, 1, 1], 'facecolor', col, 'edgecolor', 'w', 'linewidth', 3);
        text(ax, c-0.5, 2.5-r, num2str(CM(r, c)), 'horizontalalignment', 'center', 'fontsize', 18, ...
             'fontweight', 'bold', 'color', texto);
      end
    end
    hold(ax, 'off');
    set(ax, 'xlim', [0 2], 'ylim', [0 2], 'xtick', [0.5 1.5], 'xticklabel', {'ELA', 'Sano'}, ...
        'ytick', [0.5 1.5], 'yticklabel', {'Sano', 'ELA'}, 'box', 'off');
    xlabel(ax, 'predicho');  ylabel(ax, 'real');  title(ax, titulo, 'fontsize', 11);
  end

end


% =====================================================================
% FUNCIONES AUXILIARES
% =====================================================================

function ids = leer_ids(archivo)
  fid = fopen(archivo);  fgetl(fid);  ids = {};
  while true
    l = fgetl(fid);
    if ~ischar(l), break; end
    c = strsplit(l, ',');  ids{end+1, 1} = c{1};
  end
  fclose(fid);
end

function [p, act] = prob_ann(X, red)
  % mismos pasos que Prueba_ANN_ELA.m, pero para todos los pacientes
  Xn = ((red.ymax-red.ymin)*(X - red.valMin))./(red.valMax - red.valMin) + red.ymin;
  act = tanh(red.W1 * Xn' + red.b1);              % capa oculta
  Z2 = red.W2 * act + red.b2;                     % capa de salida
  A2 = exp(Z2 - max(Z2, [], 1));  A2 = A2 ./ sum(A2, 1);   % softmax
  p = A2(1, :)';                                  % probabilidad de ELA
end

function svm = leer_svm(archivo, X, ids, tr)
  % lee lo que guardo svm_ela.m: min, max, w, wb, a de Platt y los 3 pivotes
  fid = fopen(archivo);  fgetl(fid);
  vmin = zeros(1, 6);  vmax = zeros(1, 6);  w = zeros(6, 1);
  for j = 1:6
    c = strsplit(fgetl(fid), ',', 'CollapseDelimiters', false);
    vmin(j) = str2double(c{2});  vmax(j) = str2double(c{3});  w(j) = str2double(c{4});
  end
  c = strsplit(fgetl(fid), ',', 'CollapseDelimiters', false);  svm.wb = str2double(c{4});
  c = strsplit(fgetl(fid), ',', 'CollapseDelimiters', false);  svm.a  = str2double(c{4});
  c = strsplit(fgetl(fid), ',', 'CollapseDelimiters', false);
  svm.piv = [find(strcmp(ids, c{2})); find(strcmp(ids, c{3})); find(strcmp(ids, c{4}))];
  fclose(fid);
  svm.w = w;
  Z = 0.9 * (X - vmin) ./ (vmax - vmin) + 0.1;    % normalizacion 0.1 - 1
  svm.res = Z * w + svm.wb;                       % res = w*x + wb
  % solo para la grafica: eje vertical = lo que queda al quitar la direccion w
  R = Z - (Z*w)/(w'*w) * w';
  [~, ~, V] = svd(R(tr, :), 'econ');
  svm.orto = R * V(:, 1);
end

function [precision, exactitud, recall, F1] = metricas(pred, y, idx)
  VP = sum(pred & y == 1 & idx);  FN = sum(~pred & y == 1 & idx);
  FP = sum(pred & y == 0 & idx);  VN = sum(~pred & y == 0 & idx);
  precision = VP / max(VP + FP, 1);
  exactitud = (VP + VN) / max(VP + FP + FN + VN, 1);
  recall    = VP / max(FN + VP, 1);
  F1        = 2*precision*recall / max(precision + recall, eps);
end
