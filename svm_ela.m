function svm_ela(modo)
%SVM con 3 pivotes:  Sano (-1)  vs  ELA (+1)
%svm_ela abre la interfaz
%svm_ela('prueba')  solo entrena y guarda coeficientes_svm.csv (lo usa interfaz_ELA)
  if nargin < 1, modo = 'gui'; end
  clc; close all;


  %Leer la base de datos
  datos = dlmread('caracteristicas_ELA.csv', ',', 1, 1);
  y  = datos(:, 1);              % 1 ELA, 0 Sano
  tr = datos(:, 2) == 1;         % 1 entrenamiento, 0 prueba
  X  = datos(:, 4:9);            % las 6 caracteristicas
  fid = fopen('caracteristicas_ELA.csv');  fgetl(fid);
  ids = cell(size(X, 1), 1);
  for k = 1:size(X, 1)
    c = strsplit(fgetl(fid), ',');  ids{k} = c{1};
  end
  fclose(fid);
  idxTr = find(tr);  idxTe = find(~tr);
  nombres = {'Desv. F0 vocales (Hz)', 'Desv. F0 sílabas (Hz)', 'Jitter vocales', ...
             'HNR vocales (dB)', 'Duración vocal (s)', 'Irregularidad sílabas'};

  %ln a desv F0 vocales, desv F0 silabas y jitter
  T = X;
  T(:, 1:3) = log(X(:, 1:3));

  %Normalizar de 0.1 a 1 con el min y max de entrenamiento (igual que el Excel)
  vmin = min(T(idxTr, :));
  vmax = max(T(idxTr, :));
  Z = 0.9 * (T - vmin) ./ (vmax - vmin) + 0.1;
  sig = 2*y - 1;                 % Sano -1, ELA +1



  %  PASO 0: Eleccion de pivotes
  %  0.1  Distancia (Pitagoras) entre cada sano y cada ELA de entrenamiento
  %       y se ordenan de la mas chica a la mas grande.
  %  0.2  Pivotes 1 y 2: la pareja con la distancia mas chica.
  %  0.3  Tercer pivote: se prueban, en orden, las siguientes distancias
  %       mas chicas que usan a uno de los dos primeros pivotes.
  %       Con cada intento se calcula el hiperplano y se cuentan los pacientes
  %       que quedan del lado equivocado. Se queda el de menos errores.
  A = idxTr(y(idxTr) == 0);      % sanos (-1)
  B = idxTr(y(idxTr) == 1);      % ELA (+1)

  %0.1 Lista de todas las distancias
  n = 0;
  for i = 1:length(A)
    for j = 1:length(B)
      n = n + 1;
      lista_d(n) = sqrt(sum((Z(B(j), :) - Z(A(i), :)).^2));
      lista_a(n) = A(i);
      lista_b(n) = B(j);
    end
  end
  [~, orden] = sort(lista_d);
  lista_d = lista_d(orden);  lista_a = lista_a(orden);  lista_b = lista_b(orden);

  printf('\n================ PASO 0 ================\n');
  printf('Se calcularon %d distancias.\n', n);

  %0.2 Pivotes 1 y 2: la distancia mas chica
  k = 1;
  while lista_d(k) == 0
    k = k + 1;
  end
  a = lista_a(k);  b = lista_b(k);
  printf('Distancia mas chica: %s (Sano) con %s (ELA) = %.4f\n', ids{a}, ids{b}, lista_d(k));

  %0.3 Tercer pivote
  mejor_errores = 1000;
  intento = 0;
  for m = k+1:n
    a2 = lista_a(m);  b2 = lista_b(m);
    if a2 == a && b2 ~= b
      t = b2;                    % tercer pivote ELA (+1)
    elseif b2 == b && a2 ~= a
      t = a2;                    % tercer pivote Sano (-1)
    else
      continue;                  % no usa a los primeros pivotes
    end
    intento = intento + 1;

    P = [a; b; t];
    [w, alfa, Delta] = calcular_linea([Z(P, :) ones(3, 1)], sig(P)');
    if abs(Delta) < 1e-10
      continue;                  % sin solucion
    end
    res = Z(idxTr, :)*w(1:6)' + w(7);
    errores = sum(res .* sig(idxTr) <= 0);

    if errores < mejor_errores
      mejor_errores = errores;  mejor_intento = intento;  piv = P;
    end
  end
  printf('(se revisaron %d intentos en total)\n', intento);
  printf('>>> Tercer pivote: %s (%+d), intento %d con %d errores en entrenamiento\n', ...
         ids{piv(3)}, sig(piv(3)), mejor_intento, mejor_errores);




  %PASO 1 y 2: Con los pivotes elegidos se calculan las alfas y w
  [w, alfa, Delta, D] = calcular_linea([Z(piv, :) ones(3, 1)], sig(piv)');
  wb = w(7);  w = w(1:6)';
  printf('\n================ SVM ================\n');
  printf('Pivotes: %s (%+d)   %s (%+d)   %s (%+d)\n', ids{piv(1)}, sig(piv(1)), ...
         ids{piv(2)}, sig(piv(2)), ids{piv(3)}, sig(piv(3)));
  printf('Delta = %.4g  Delta1 = %.4g  Delta2 = %.4g  Delta3 = %.4g\n', Delta, D(1), D(2), D(3));
  printf('alfa1 = %.4f   alfa2 = %.4f   alfa3 = %.4f\n', alfa(1), alfa(2), alfa(3));
  printf('w = [%s]   wb = %.4f\n', sprintf('%.4f ', w), wb);




  %PASO 3: Clasificar a todos los pacientes
  %res = w*x + wb       res > 0 ELA,  res < 0 Sano
  %Probabilidad (Platt): P(ELA) = 1 / (1 + e^(-a*res)), "a" se ajusta con los de entrenamiento
  res = Z*w + wb;
  a = platt(res(idxTr), y(idxTr));
  printf('Platt: a = %.4f\n', a);

  %matrices de confusion [VP FN; FP VN]
  pred = res > 0;
  CMtr = [sum(y==1 & pred & tr),  sum(y==1 & ~pred & tr);  sum(y==0 & pred & tr),  sum(y==0 & ~pred & tr)];
  CMte = [sum(y==1 & pred & ~tr), sum(y==1 & ~pred & ~tr); sum(y==0 & pred & ~tr), sum(y==0 & ~pred & ~tr)];
  reporte('ENTRENAMIENTO', CMtr);
  reporte('PRUEBA', CMte);

  %guardar los coeficientes para la interfaz
  fid = fopen('coeficientes_svm.csv', 'w');
  fprintf(fid, 'caracteristica,min_entrenamiento,max_entrenamiento,w\n');
  nomT = {'ln Desv. F0 vocales', 'ln Desv. F0 silabas', 'ln Jitter vocales', ...
          'HNR vocales', 'Duracion vocal', 'Irregularidad silabas'};
  for i = 1:6
    fprintf(fid, '%s,%.10g,%.10g,%.10g\n', nomT{i}, vmin(i), vmax(i), w(i));
  end
  fprintf(fid, 'wb,,,%.10g\n', wb);
  fprintf(fid, 'platt_a,,,%.10g\n', a);
  fprintf(fid, 'pivotes,%s,%s,%s\n', ids{piv(1)}, ids{piv(2)}, ids{piv(3)});
  fclose(fid);
  disp('Coeficientes guardados en coeficientes_svm.csv');

  if strcmp(modo, 'prueba')
    return;
  end

  %eje vertical de la grafica: lo que queda al quitar la direccion de w
  R = Z - (Z*w)/(w'*w) * w';
  [~, ~, V] = svd(R(idxTr, :), 'econ');
  vProy = V(:, 1);
  orto = R * vProy;




  % ======================================================================================
  %  PASO 4: Interfaz grafica

  %paletita de colores
  fondo   = [250 248 255] / 255;
  oscuro  = [47 46 65] / 255;
  lila    = [209 196 233] / 255;
  coral   = [255 171 145] / 255;     % ELA
  azul    = [144 202 249] / 255;     % Sano
  coral2  = 0.78*fondo + 0.22*coral;
  azul2   = 0.78*fondo + 0.22*azul;
  linea   = 0.68*coral + 0.32*oscuro;

  f = figure('name', 'Clasificador SVM - ELA vs Sano', 'numbertitle', 'off', 'menubar', 'none', ...
             'units', 'normalized', 'position', [0.08 0.1 0.84 0.78], 'color', fondo);

  % Panel de datos (izquierda)
  uicontrol(f, 'style', 'text', 'string', 'Datos del paciente', 'units', 'normalized', ...
            'position', [0.015 0.925 0.25 0.05], 'fontsize', 13, 'fontweight', 'bold', ...
            'horizontalalignment', 'left', 'foregroundcolor', oscuro, 'backgroundcolor', fondo);
  for i = 1:6
    yPos = 0.86 - 0.058*(i-1);
    uicontrol(f, 'style', 'text', 'string', nombres{i}, 'units', 'normalized', ...
              'position', [0.015 yPos 0.135 0.045], 'fontsize', 9.5, 'horizontalalignment', 'left', ...
              'foregroundcolor', oscuro, 'backgroundcolor', fondo);
    G.hIn(i) = uicontrol(f, 'style', 'edit', 'string', '', 'units', 'normalized', ...
              'position', [0.152 yPos+0.003 0.095 0.047], 'fontsize', 10, ...
              'foregroundcolor', oscuro, 'backgroundcolor', [1 1 1]);
  end

  uicontrol(f, 'style', 'text', 'string', 'Cargar paciente de prueba:', 'units', 'normalized', ...
            'position', [0.015 0.455 0.235 0.035], 'fontsize', 9.5, 'horizontalalignment', 'left', ...
            'foregroundcolor', oscuro, 'backgroundcolor', fondo);
  lista = {'(elegir)'};
  for q = 1:numel(idxTe)
    k = idxTe(q);
    if y(k) == 1, clase = 'ELA'; else, clase = 'Sano'; end
    lista{end+1} = sprintf('%s (%s)', ids{k}, clase);
  end
  G.hPop = uicontrol(f, 'style', 'popupmenu', 'string', lista, 'value', 1, 'units', 'normalized', ...
            'position', [0.015 0.415 0.232 0.04], 'fontsize', 10, 'backgroundcolor', [1 1 1], ...
            'foregroundcolor', oscuro, 'callback', @cargar_paciente);

  uicontrol(f, 'style', 'pushbutton', 'string', 'CLASIFICAR', 'units', 'normalized', ...
            'position', [0.015 0.335 0.232 0.065], 'fontsize', 11, 'fontweight', 'bold', ...
            'foregroundcolor', oscuro, 'backgroundcolor', lila, 'callback', @clasificar);

  uicontrol(f, 'style', 'text', 'string', 'res = w·x + wb:', 'units', 'normalized', ...
            'position', [0.015 0.285 0.135 0.037], 'fontsize', 9.5, 'horizontalalignment', 'left', ...
            'foregroundcolor', oscuro, 'backgroundcolor', fondo);
  G.hRes = uicontrol(f, 'style', 'text', 'string', '-', 'units', 'normalized', ...
            'position', [0.15 0.285 0.097 0.037], 'fontsize', 9.5, 'fontweight', 'bold', ...
            'horizontalalignment', 'right', 'foregroundcolor', oscuro, 'backgroundcolor', fondo);
  uicontrol(f, 'style', 'text', 'string', 'Probabilidad ELA:', 'units', 'normalized', ...
            'position', [0.015 0.245 0.135 0.037], 'fontsize', 9.5, 'horizontalalignment', 'left', ...
            'foregroundcolor', oscuro, 'backgroundcolor', fondo);
  G.hP = uicontrol(f, 'style', 'text', 'string', '-', 'units', 'normalized', ...
            'position', [0.15 0.245 0.097 0.037], 'fontsize', 9.5, 'fontweight', 'bold', ...
            'horizontalalignment', 'right', 'foregroundcolor', oscuro, 'backgroundcolor', fondo);

  uicontrol(f, 'style', 'text', 'string', 'Diagnóstico', 'units', 'normalized', ...
            'position', [0.015 0.195 0.232 0.04], 'fontsize', 10.5, 'fontweight', 'bold', ...
            'horizontalalignment', 'left', 'foregroundcolor', oscuro, 'backgroundcolor', fondo);
  G.hDx = uicontrol(f, 'style', 'text', 'string', 'Escribe los datos y pica CLASIFICAR', ...
            'units', 'normalized', 'position', [0.015 0.12 0.232 0.07], 'fontsize', 10, ...
            'fontweight', 'bold', 'foregroundcolor', oscuro, 'backgroundcolor', lila);
  G.hAviso = uicontrol(f, 'style', 'text', 'string', '', 'units', 'normalized', ...
            'position', [0.015 0.015 0.232 0.095], 'fontsize', 8.5, 'horizontalalignment', 'left', ...
            'foregroundcolor', oscuro, 'backgroundcolor', fondo);

  % Grafica (centro)
  ax = axes('parent', f, 'position', [0.30 0.13 0.45 0.73]);  hold(ax, 'on');  grid(ax, 'on');  box(ax, 'on');
  xmin = min(min(res), -1.5) - 0.5;  xmax = max(max(res), 1.5) + 0.5;
  ymin = min(orto) - 0.5;            ymax = max(orto) + 0.5;
  patch(ax, [xmin 0 0 xmin], [ymin ymin ymax ymax], azul2, 'edgecolor', 'none');
  patch(ax, [0 xmax xmax 0], [ymin ymin ymax ymax], coral2, 'edgecolor', 'none');
  hp(1) = plot(ax, [0 0], [ymin ymax], '-', 'color', linea, 'linewidth', 2.4);
  hp(2) = plot(ax, [-1 -1], [ymin ymax], '--', 'color', linea, 'linewidth', 1.2);
  plot(ax, [1 1], [ymin ymax], '--', 'color', linea, 'linewidth', 1.2);
  hp(3) = plot(ax, res(tr & y==0), orto(tr & y==0), 'o', 'markersize', 6, 'markerfacecolor', azul, 'markeredgecolor', oscuro);
  hp(4) = plot(ax, res(tr & y==1), orto(tr & y==1), 'o', 'markersize', 6, 'markerfacecolor', coral, 'markeredgecolor', oscuro);
  hp(5) = plot(ax, res(~tr & y==0), orto(~tr & y==0), '^', 'markersize', 7, 'markerfacecolor', azul, 'markeredgecolor', oscuro);
  hp(6) = plot(ax, res(~tr & y==1), orto(~tr & y==1), '^', 'markersize', 7, 'markerfacecolor', coral, 'markeredgecolor', oscuro);
  hp(7) = plot(ax, res(piv), orto(piv), 's', 'markersize', 12, 'markeredgecolor', oscuro, 'linewidth', 2);
  G.hPunto = plot(ax, NaN, NaN, 'p', 'markersize', 15, 'markerfacecolor', oscuro, 'markeredgecolor', oscuro);
  hp(8) = G.hPunto;
  axis(ax, [xmin xmax ymin ymax]);
  set(ax, 'color', fondo, 'xcolor', oscuro, 'ycolor', oscuro);
  xlabel(ax, 'res = w·x + wb   (← Sano | ELA →)');
  ylabel(ax, 'Variación ortogonal al hiperplano');
  title(ax, 'SVM con 3 pivotes (6 características)', 'fontsize', 13, 'fontweight', 'bold', 'color', oscuro);
  legend(ax, hp, {'Frontera res=0', 'Márgenes res=±1', 'Entrenamiento: Sano', 'Entrenamiento: ELA', ...
                  'Prueba: Sano', 'Prueba: ELA', 'Pivotes', 'Muestra'}, ...
         'location', 'northoutside', 'orientation', 'horizontal');

  % Matrices de confusion (derecha)
  uicontrol(f, 'style', 'text', 'string', 'Matrices de confusión', 'units', 'normalized', ...
            'position', [0.77 0.925 0.22 0.05], 'fontsize', 13, 'fontweight', 'bold', ...
            'foregroundcolor', oscuro, 'backgroundcolor', fondo);
  axTr = axes('parent', f, 'position', [0.80 0.60 0.17 0.24]);
  axTe = axes('parent', f, 'position', [0.80 0.20 0.17 0.24]);
  dibujar_cm(axTr, CMtr, 'Entrenamiento', azul, coral, fondo, oscuro);
  dibujar_cm(axTe, CMte, 'Prueba', azul, coral, fondo, oscuro);
  uicontrol(f, 'style', 'text', 'units', 'normalized', 'position', [0.77 0.03 0.22 0.06], ...
            'string', sprintf('Pivotes: %s (-1), %s (+1), %s (%+d)', ids{piv(1)}, ids{piv(2)}, ids{piv(3)}, sig(piv(3))), ...
            'fontsize', 9, 'foregroundcolor', oscuro, 'backgroundcolor', fondo);

  %se guarda todo en la ventana para usarlo en los botones
  G.w = w;  G.wb = wb;  G.a = a;  G.vmin = vmin;  G.vmax = vmax;  G.vProy = vProy;
  G.X = X;  G.y = y;  G.ids = ids;  G.idxTr = idxTr;  G.idxTe = idxTe;  G.nombres = nombres;
  G.coral = coral;  G.azul = azul;  G.coral2 = coral2;  G.oscuro = oscuro;
  set(f, 'userdata', G);
end


%Funcion: calcula el hiperplano con 3 pivotes (metodo visto en clase)
%S = pivotes [x1 ... x6 1] (uno por renglon)    r = signo de cada pivote (-1 o +1)
%Regresa w = [w1 ... w6 wb], las alfas, Delta y D = [Delta1 Delta2 Delta3]
function [w, alfa, Delta, D] = calcular_linea(S, r)
  S1 = S(1, :);  S2 = S(2, :);  S3 = S(3, :);

  % Matriz principal: productos punto Si . Sj
  M = [sum(S1.*S1)  sum(S2.*S1)  sum(S3.*S1);
       sum(S1.*S2)  sum(S2.*S2)  sum(S3.*S2);
       sum(S1.*S3)  sum(S2.*S3)  sum(S3.*S3)];

  %Regla de Cramer: k = 0 es la matriz principal (Delta),
  %k = 1, 2, 3 se cambia esa columna por los signos (Delta1, Delta2, Delta3)
  D = [0 0 0];
  for k = 0:3
    A = M;
    if k > 0
      A(:, k) = r';
    end
    %Determinante por Sarrus
    baja = A(1,1)*A(2,2)*A(3,3) + A(2,1)*A(3,2)*A(1,3) + A(3,1)*A(1,2)*A(2,3);
    sube = A(1,3)*A(2,2)*A(3,1) + A(2,3)*A(3,2)*A(1,1) + A(3,3)*A(1,2)*A(2,1);
    if k == 0
      Delta = baja - sube;
    else
      D(k) = baja - sube;
    end
  end

  if abs(Delta) < 1e-10          % no tiene solucion
    w = zeros(1, 7);  alfa = [0 0 0];
    return;
  end
  alfa = D / Delta;                                   % alfa_k = Delta_k / Delta
  w = alfa(1)*S1 + alfa(2)*S2 + alfa(3)*S3;           % w = [w1 ... w6 wb]
end


%Probabilidad: P(ELA) = 1 / (1 + e^(-a*res))
%"a" se busca para que se ajuste lo mejor posible a los de entrenamiento
function a = platt(res, y)
  error_platt = @(a) -sum(y.*log(max(1./(1+exp(-a*res)), 1e-12)) + ...
                          (1-y).*log(max(1-1./(1+exp(-a*res)), 1e-12)));
  a = fminsearch(error_platt, 1, optimset('TolX', 1e-10, 'TolFun', 1e-12));
end


%Metricas de la clase (positivo = ELA),  CM = [VP FN; FP VN]
function [precision, exactitud, recall, F1] = metricas(CM)
  VP = CM(1,1);  FN = CM(1,2);  FP = CM(2,1);  VN = CM(2,2);
  precision = VP / max(VP + FP, 1);
  exactitud = (VP + VN) / max(VP + FP + FN + VN, 1);
  recall    = VP / max(FN + VP, 1);
  F1        = 2*precision*recall / max(precision + recall, eps);
end


function reporte(nombre, CM)
  [pre, ex, rec, F1] = metricas(CM);
  printf('\n--- %s (n=%d) ---\n', nombre, sum(CM(:)));
  printf('                Pred. ELA  Pred. Sano\n');
  printf('Real ELA        %6d     %6d\n', CM(1,1), CM(1,2));
  printf('Real Sano       %6d     %6d\n', CM(2,1), CM(2,2));
  printf('Precision:     %.1f %%\n', 100*pre);
  printf('Exactitud:     %.1f %%\n', 100*ex);
  printf('Exhaustividad: %.1f %%\n', 100*rec);
  printf('F1:            %.1f %%\n', 100*F1);
end


function dibujar_cm(ax, CM, nombre, azul, coral, fondo, oscuro)
  %filas: real ELA / Sano     columnas: predicho ELA / Sano
  hold(ax, 'on');
  for r = 1:2
    for c = 1:2
      if r == c, col = 0.55*azul + 0.45*fondo; else, col = 0.55*coral + 0.45*fondo; end
      patch(ax, [c-1 c c c-1], [2-r 2-r 3-r 3-r], col, 'edgecolor', oscuro, 'linewidth', 1);
      text(ax, c-0.5, 2.5-r, num2str(CM(r,c)), 'fontsize', 16, 'fontweight', 'bold', ...
           'color', oscuro, 'horizontalalignment', 'center');
    end
  end
  set(ax, 'xlim', [0 2], 'ylim', [0 2], 'xtick', [0.5 1.5], 'xticklabel', {'ELA', 'Sano'}, ...
      'ytick', [0.5 1.5], 'yticklabel', {'Sano', 'ELA'}, 'fontsize', 9, 'color', fondo, ...
      'xcolor', oscuro, 'ycolor', oscuro);
  xlabel(ax, 'Predicción');  ylabel(ax, 'Real');
  [pre, ex, rec, F1] = metricas(CM);
  title(ax, sprintf('%s (n=%d)\nPrec. %.1f%%  Exact. %.1f%%\nRecall %.1f%%  F1 %.1f%%', ...
        nombre, sum(CM(:)), 100*pre, 100*ex, 100*rec, 100*F1), ...
        'fontsize', 8.5, 'fontweight', 'bold', 'color', oscuro);
end


% ---------------------------------------------------------------------
%  Funcion del boton CLASIFICAR (interfaz)
% ---------------------------------------------------------------------
function clasificar(~, ~)
  G = get(gcf, 'userdata');
  x = zeros(1, 6);
  for i = 1:6
    x(i) = str2double(get(G.hIn(i), 'string'));
  end
  if any(isnan(x)) || any(x <= 0)
    set(G.hRes, 'string', '-');  set(G.hP, 'string', '-');
    set(G.hDx, 'string', 'Datos no válidos', 'backgroundcolor', G.coral2);
    set(G.hAviso, 'string', sprintf('Escribe numeros mayores que 0\n(usa punto: 4.5)'));
    set(G.hPunto, 'xdata', NaN, 'ydata', NaN);
    return;
  end

  % --- mismo calculo que el Excel ---
  t = x;  t(1:3) = log(x(1:3));
  z = 0.9 * (t - G.vmin) ./ (G.vmax - G.vmin) + 0.1;
  res = z*G.w + G.wb;
  p = 1 / (1 + exp(-G.a*res));
  orto = (z - (z*G.w)/(G.w'*G.w) * G.w') * G.vProy;

  set(G.hRes, 'string', sprintf('%.4f', res));
  set(G.hP, 'string', sprintf('%.1f %%', 100*p));
  if res > 0
    set(G.hDx, 'string', 'ELA', 'backgroundcolor', G.coral);
    col = G.coral;
  else
    set(G.hDx, 'string', 'Sano', 'backgroundcolor', G.azul);
    col = G.azul;
  end
  set(G.hPunto, 'xdata', res, 'ydata', orto, 'markerfacecolor', col, 'markeredgecolor', G.oscuro);

  %aviso si algun valor queda fuera de lo que vio el entrenamiento
  fuera = x < min(G.X(G.idxTr, :)) | x > max(G.X(G.idxTr, :));
  msg = '';
  if any(fuera)
    msg = ['Fuera del rango de entrenamiento: ' strjoin(G.nombres(fuera), ', ')];
  end
  pos = get(G.hPop, 'value') - 1;
  if pos >= 1
    k = G.idxTe(pos);
    if G.y(k) == 1, real = 'ELA'; else, real = 'Sano'; end
    msg = sprintf('%s\nClase real de %s: %s', msg, G.ids{k}, real);
  end
  set(G.hAviso, 'string', msg);
end


% ---------------------------------------------------------------------
%  Funcion de la lista de pacientes de prueba (interfaz)
% ---------------------------------------------------------------------
function cargar_paciente(~, ~)
  G = get(gcf, 'userdata');
  pos = get(G.hPop, 'value') - 1;
  if pos < 1, return; end
  k = G.idxTe(pos);
  for i = 1:6
    set(G.hIn(i), 'string', sprintf('%.6g', G.X(k, i)));
  end
  clasificar();
end
