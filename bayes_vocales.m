1;

% PARTE 1: LEER LOS DATOS

function nombres = nombres_caracteristicas()
  nombres = {"ln Desv. F0 vocales", "ln Desv. F0 sílabas", "ln Jitter vocales", ...
             "HNR vocales", "Duración vocal", "Irregularidad sílabas"};
end

function X = transformar(raw)
% a las 3 primeras les sacamos logaritmo natural (columnas K, L y M del Excel)
  X = raw;
  X(:, 1) = log(raw(:, 1));     % desv F0 vocales
  X(:, 2) = log(raw(:, 2));     % desv F0 silabas
  X(:, 3) = log(raw(:, 3));     % jitter
end

function datos = leer_datos(archivo)
% columnas del csv: ID, clase (1 = ELA), entrenamiento (1 = si), habla,
% desv F0 vocales, desv F0 silabas, jitter, HNR, duracion, irregularidad
  fid = fopen(archivo, "r");
  if fid == -1
    error("No se encontro %s, tiene que estar en la misma carpeta", archivo);
  end
  fgetl(fid);
  datos.id = {};  datos.clase = {};  datos.conjunto = {};  raw = [];
  while true
    linea = fgetl(fid);
    if ~ischar(linea), break; end
    linea = strtrim(linea);
    if isempty(linea), continue; end
    c = strsplit(linea, ",");
    datos.id{end+1, 1} = c{1};
    if str2double(c{2}) == 1, datos.clase{end+1, 1} = "ELA"; else, datos.clase{end+1, 1} = "Sano"; end
    if str2double(c{3}) == 1, datos.conjunto{end+1, 1} = "Entrenamiento"; else, datos.conjunto{end+1, 1} = "Prueba"; end
    raw(end+1, :) = str2double(c(5:10));
  end
  fclose(fid);
  datos.raw = raw;
  datos.X   = transformar(raw);
  datos.real = 1 + strcmp(datos.clase, "ELA");          % 1 = Sano, 2 = ELA
  datos.es_entren = strcmp(datos.conjunto, "Entrenamiento");
end

% PARTE 2: BAYESIANO INGENUO

function modelo = entrenar_bayes(datos)
  modelo.clases = {"Sano", "ELA"};
  modelo.nombres = nombres_caracteristicas();
  total = sum(datos.es_entren);
  for c = 1:2
    filas = datos.X(datos.real == c & datos.es_entren, :);
    modelo.media(c, :)    = mean(filas);
    modelo.varianza(c, :) = var(filas);
    modelo.prior(c)       = size(filas, 1) / total;
  end
end

function r = clasificar_bayes(v, modelo)


% CLASIFICAR a
% v = sus 6 caracteristicas (ya con ln)
% r.p_x       = P(x/clase) de cada caracteristica
% r.verosim   = producto de las 6
% r.numerador = verosimilitud * P(clase)
% r.post      = probabilidad final de Sano y ELA
% r.clase     = 1 Sano, 2 ELA

  p_x = zeros(6, 2);
  for c = 1:2
    for j = 1:6
      media    = modelo.media(c, j);
      varianza = modelo.varianza(c, j);
      p_x(j, c) = 1 / sqrt(2*pi*varianza) * exp(-(v(j) - media)^2 / (2*varianza));
    end
  end
  r.p_x       = p_x;
  r.verosim   = prod(p_x, 1);
  r.numerador = r.verosim .* modelo.prior;
  evidencia   = sum(r.numerador);
  if evidencia == 0
    r.post = [0.5 0.5];
  else
    r.post = r.numerador / evidencia;
  end
  r.clase = 1 + (r.numerador(2) > r.numerador(1));    % igual que =SI(E>D;"ELA";"Sano")
end

function ev = evaluar(modelo, datos)

% clasifica a las 100 personas y saca las matrices de confusion
% (filas = real, columnas = lo que dijo el modelo; 1 = Sano, 2 = ELA)
  n = size(datos.X, 1);
  pred = zeros(n, 1);  prob_ela = zeros(n, 1);
  for i = 1:n
    r = clasificar_bayes(datos.X(i, :), modelo);
    pred(i) = r.clase;
    prob_ela(i) = r.post(2);
  end
  ev.pred = pred;
  ev.prob_ela = prob_ela;
  ev.conf_entren = zeros(2, 2);
  ev.conf_prueba = zeros(2, 2);
  for a = 1:2
    for b = 1:2
      ev.conf_entren(a, b) = sum(datos.real == a & pred == b &  datos.es_entren);
      ev.conf_prueba(a, b) = sum(datos.real == a & pred == b & ~datos.es_entren);
    end
  end
  ev.acc_entren = trace(ev.conf_entren) / sum(ev.conf_entren(:));
  ev.acc_prueba = trace(ev.conf_prueba) / sum(ev.conf_prueba(:));
end

% PARTE 3: GRAFICAS


function col = color_clase(c)
  if c == 1, col = [0.64 0.87 0.70]; else, col = [0.97 0.68 0.82]; end    % verde Sano, rosa ELA
end

function col = color_texto(c)
  if c == 1, col = [0.33 0.66 0.45]; else, col = [0.90 0.42 0.64]; end
end

function dibujar_campanas(fig)
% campanas de Gauss de Sano y ELA para la caracteristica elegida,
% con una linea punteada en el valor de la persona
  h = getappdata(fig, "h");  modelo = getappdata(fig, "modelo");
  p = getappdata(fig, "persona");
  j = get(h.sel_carac, "value");
  mu = modelo.media(:, j);  sd = sqrt(modelo.varianza(:, j));

  x = linspace(min(mu - 3.5*sd), max(mu + 3.5*sd), 300);
  if ~isempty(p)
    x = linspace(min([x(1), p.v(j)]), max([x(end), p.v(j)]), 300);
  end
  cla(h.ax_campana);  hold(h.ax_campana, "on");
  for c = 1:2
    y = 1/sqrt(2*pi*sd(c)^2) * exp(-(x - mu(c)).^2 / (2*sd(c)^2));
    plot(h.ax_campana, x, y, "color", color_texto(c), "linewidth", 3);
  end
  if ~isempty(p)
    yl = ylim(h.ax_campana);
    plot(h.ax_campana, [p.v(j) p.v(j)], [0 yl(2)*1.05], "--", "color", [0.35 0.35 0.45], "linewidth", 2);
  end
  hold(h.ax_campana, "off");
  set(h.ax_campana, "box", "on", "xlim", [x(1) x(end)]);
  xlabel(h.ax_campana, modelo.nombres{j});  ylabel(h.ax_campana, "densidad");
  legend(h.ax_campana, [modelo.clases, {"esta persona"}](1:2 + ~isempty(p)), "location", "northeast");
end

function dibujar_confusion(ax, conf, acc, titulo)

% verde = acierto, rosa = error. Mismo orden que el Excel: ELA, Sano
  orden = [2 1];
  cla(ax);  hold(ax, "on");
  for a = 1:2
    for b = 1:2
      x = b - 1;  y = 2 - a;
      if a == b, col = [0.80 0.93 0.84]; else, col = [0.98 0.84 0.88]; end
      rectangle("parent", ax, "position", [x y 1 1], "facecolor", col, "edgecolor", "w", "linewidth", 3);
      text(x + 0.5, y + 0.5, sprintf("%d", conf(orden(a), orden(b))), "parent", ax, ...
           "horizontalalignment", "center", "fontsize", 22, "fontweight", "bold", "color", [0.30 0.28 0.40]);
    end
  end
  hold(ax, "off");
  nom = {"ELA", "Sano"};
  set(ax, "xlim", [0 2], "ylim", [0 2], "xtick", [0.5 1.5], "xticklabel", nom, ...
          "ytick", [0.5 1.5], "yticklabel", fliplr(nom), "box", "off");
  xlabel(ax, "predicho");  ylabel(ax, "real");
  title(ax, sprintf("%s: %.1f %% de acierto", titulo, 100*acc));
end


% PARTE 4: BOTONES DE LA INTERFAZ


function mostrar_persona(fig, i)
  h = getappdata(fig, "h");  modelo = getappdata(fig, "modelo");  datos = getappdata(fig, "datos");
  v = datos.X(i, :);
  r = clasificar_bayes(v, modelo);
  setappdata(fig, "persona", struct("v", v));

  % tabla: valor, promedios y P(x|clase)
  t = cell(6, 5);
  for j = 1:6
    t{j, 1} = sprintf("%.4f", v(j));
    t{j, 2} = sprintf("%.4f", modelo.media(1, j));
    t{j, 3} = sprintf("%.4f", modelo.media(2, j));
    t{j, 4} = sprintf("%.4f", r.p_x(j, 1));
    t{j, 5} = sprintf("%.4f", r.p_x(j, 2));
  end
  set(h.tabla, "data", t);

  % resultado
  set(h.resultado, "string", upper(modelo.clases{r.clase}), "foregroundcolor", color_texto(r.clase));
  set(h.confianza, "string", sprintf("con %.1f %% de probabilidad", 100*max(r.post)));
  set(h.real, "string", sprintf("%s  -  real: %s  -  %s", datos.id{i}, datos.clase{i}, datos.conjunto{i}));
  if strcmp(datos.clase{i}, modelo.clases{r.clase})
    set(h.acierto, "string", "¿Acertó?  SÍ", "foregroundcolor", [0.33 0.62 0.45]);
  else
    set(h.acierto, "string", "¿Acertó?  NO", "foregroundcolor", [0.85 0.40 0.45]);
  end

  % barras de probabilidad
  cla(h.ax_prob);  hold(h.ax_prob, "on");
  for c = 1:2
    rectangle("parent", h.ax_prob, "position", [0, c-0.3, max(100*r.post(c), 0.01), 0.6], ...
              "facecolor", color_clase(c), "edgecolor", "none");
    text(min(100*r.post(c) + 2, 72), c, sprintf("%.1f %%", 100*r.post(c)), "parent", h.ax_prob, ...
         "fontsize", 11, "fontweight", "bold", "color", [0.35 0.35 0.45]);
  end
  hold(h.ax_prob, "off");
  set(h.ax_prob, "ytick", 1:2, "yticklabel", modelo.clases, "xlim", [0 100], "ylim", [0.4 2.6]);
  xlabel(h.ax_prob, "probabilidad final (%)");

  dibujar_campanas(fig);

  printf("\n--- %s ---\n", datos.id{i});
  for j = 1:6, printf("%-22s %.10g\n", modelo.nombres{j}, v(j)); end
  printf("P(Sano)=%.6f  P(ELA)=%.6f  ->  %s\n", r.post(1), r.post(2), modelo.clases{r.clase});
end

function boton_clasificar(src, ~)
% es como escribir el ID en la celda amarilla del Excel
  fig = gcbf();  if isempty(fig), fig = gcf(); end
  h = getappdata(fig, "h");  datos = getappdata(fig, "datos");
  id = strtrim(get(h.edit_id, "string"));
  i = find(strcmpi(datos.id, id), 1);
  if isempty(i)
    set(h.estado, "string", sprintf("No existe el ID %s", id), "foregroundcolor", [0.80 0.35 0.45]);
    return;
  end
  mostrar_persona(fig, i);
  set(h.lista, "value", i);
  set(h.estado, "string", "Listo.", "foregroundcolor", [0.33 0.62 0.45]);
end

function boton_lista(src, ~)
  fig = gcbf();  h = getappdata(fig, "h");  datos = getappdata(fig, "datos");
  i = get(src, "value");
  set(h.edit_id, "string", datos.id{i});
  boton_clasificar(src, []);
end

function boton_carac(src, ~)
  dibujar_campanas(gcbf());
end


% PARTE 5: CREAR LA VENTANA

clc; close all;
carpeta = fileparts(mfilename("fullpath"));
archivo = fullfile(carpeta, "caracteristicas_ELA.csv");
if ~exist(archivo, "file"), archivo = "caracteristicas_ELA.csv"; end

datos  = leer_datos(archivo);
modelo = entrenar_bayes(datos);
ev     = evaluar(modelo, datos);
printf("Entrenamiento: %.1f %%   Prueba: %.1f %%\n", 100*ev.acc_entren, 100*ev.acc_prueba);

% metricas (positivo = ELA)
nombres_conj = {"ENTRENAMIENTO", "PRUEBA"};
confs = {ev.conf_entren, ev.conf_prueba};
for q = 1:2
  C = confs{q};
  VP = C(2,2);  FN = C(2,1);  FP = C(1,2);  VN = C(1,1);
  precision = VP / (VP + FP);  recall = VP / (FN + VP);
  printf("\n--- %s ---\n", nombres_conj{q});
  printf("Precision:     %.1f %%\n", 100*precision);
  printf("Exactitud:     %.1f %%\n", 100*(VP + VN) / (VP + FP + FN + VN));
  printf("Exhaustividad: %.1f %%\n", 100*recall);
  printf("F1:            %.1f %%\n", 100*2*precision*recall / (precision + recall));
end

% ---------- Colores ----------
fondo   = [0.98 0.96 0.97];
blanco  = [1 1 1];
texto   = [0.30 0.28 0.40];
gris    = [0.78 0.78 0.82];

fig = figure("name", "Clasificador Bayes: Sano vs ELA", "numbertitle", "off", "menubar", "none", ...
             "color", fondo, "units", "normalized", "position", [0.06 0.06 0.88 0.86]);

% ---------- Encabezado ----------
enc = uipanel("parent", fig, "units", "normalized", "position", [0 0.91 1 0.09], ...
              "backgroundcolor", gris, "bordertype", "none");
uicontrol("parent", enc, "style", "text", "string", "Detección de ELA por la voz", "units", "normalized", ...
          "position", [0 0.42 1 0.5], "fontsize", 18, "fontweight", "bold", ...
          "horizontalalignment", "center", "backgroundcolor", gris, "foregroundcolor", texto);
uicontrol("parent", enc, "style", "text", ...
          "string", "Sano  vs  ELA con habla afectada  -  vocales (VOC-ALS)  -  bayesiano ingenuo en Octave", ...
          "units", "normalized", "position", [0 0.05 1 0.38], "fontsize", 10, ...
          "horizontalalignment", "center", "backgroundcolor", gris, "foregroundcolor", [0.35 0.33 0.45]);

% ---------- Controles (izquierda) ----------
pc = uipanel("parent", fig, "title", "Controles", "units", "normalized", "position", [0.012 0.02 0.19 0.875], ...
             "backgroundcolor", blanco, "fontsize", 11, "fontweight", "bold", "foregroundcolor", texto);
uicontrol("parent", pc, "style", "text", "string", "ID a probar", "units", "normalized", ...
          "position", [0.07 0.93 0.86 0.04], "fontsize", 10, "fontweight", "bold", ...
          "backgroundcolor", blanco, "foregroundcolor", texto);
h.edit_id = uicontrol("parent", pc, "style", "edit", "string", "CT004", "units", "normalized", ...
          "position", [0.07 0.87 0.86 0.05], "fontsize", 13, "backgroundcolor", [1 0.97 0.65], ...
          "foregroundcolor", texto, "callback", @boton_clasificar);
uicontrol("parent", pc, "style", "pushbutton", "string", "CLASIFICAR", "units", "normalized", ...
          "position", [0.07 0.79 0.86 0.065], "fontsize", 14, "fontweight", "bold", ...
          "backgroundcolor", [0.96 0.70 0.76], "foregroundcolor", [0.55 0.18 0.32], "callback", @boton_clasificar);
uicontrol("parent", pc, "style", "text", "string", "o elige de la lista", "units", "normalized", ...
          "position", [0.07 0.75 0.86 0.035], "fontsize", 9, ...
          "backgroundcolor", blanco, "foregroundcolor", [0.55 0.52 0.64]);
etiq_lista = cell(length(datos.id), 1);
for i = 1:length(datos.id)
  etiq_lista{i} = sprintf("%s  (%s, %s)", datos.id{i}, datos.clase{i}, lower(datos.conjunto{i}(1:4)));
end
h.lista = uicontrol("parent", pc, "style", "listbox", "string", etiq_lista, "units", "normalized", ...
          "position", [0.07 0.11 0.86 0.635], "fontsize", 9, "backgroundcolor", [0.98 0.97 1], ...
          "foregroundcolor", texto, "callback", @boton_lista);
h.estado = uicontrol("parent", pc, "style", "text", "string", "Listo.", "units", "normalized", ...
          "position", [0.05 0.05 0.9 0.05], "fontsize", 9, "backgroundcolor", blanco, "foregroundcolor", [0.33 0.62 0.45]);
uicontrol("parent", pc, "style", "text", ...
          "string", sprintf("Entrenamiento: %d  -  Prueba: %d", sum(datos.es_entren), sum(~datos.es_entren)), ...
          "units", "normalized", "position", [0.03 0.005 0.94 0.04], "fontsize", 8, ...
          "backgroundcolor", blanco, "foregroundcolor", [0.55 0.52 0.64]);

% ---------- Clasificacion ----------
pr = uipanel("parent", fig, "title", "Clasificación", "units", "normalized", "position", [0.212 0.52 0.24 0.375], ...
             "backgroundcolor", blanco, "fontsize", 11, "fontweight", "bold", "foregroundcolor", texto);
h.resultado = uicontrol("parent", pr, "style", "text", "string", "---", "units", "normalized", ...
          "position", [0.03 0.50 0.94 0.30], "fontsize", 36, "fontweight", "bold", ...
          "backgroundcolor", blanco, "foregroundcolor", texto);
h.confianza = uicontrol("parent", pr, "style", "text", "string", "", "units", "normalized", ...
          "position", [0.03 0.38 0.94 0.11], "fontsize", 12, "backgroundcolor", blanco, "foregroundcolor", [0.50 0.48 0.58]);
h.acierto = uicontrol("parent", pr, "style", "text", "string", "", "units", "normalized", ...
          "position", [0.03 0.22 0.94 0.13], "fontsize", 14, "fontweight", "bold", "backgroundcolor", blanco, "foregroundcolor", texto);
h.real = uicontrol("parent", pr, "style", "text", "string", "", "units", "normalized", ...
          "position", [0.03 0.05 0.94 0.14], "fontsize", 9, "backgroundcolor", blanco, "foregroundcolor", [0.50 0.48 0.58]);

% ---------- Probabilidad final ----------
pp = uipanel("parent", fig, "title", "Probabilidad final", "units", "normalized", "position", [0.462 0.52 0.22 0.375], ...
             "backgroundcolor", blanco, "fontsize", 11, "fontweight", "bold", "foregroundcolor", texto);
h.ax_prob = axes("parent", pp, "position", [0.2 0.2 0.75 0.7]);
set(h.ax_prob, "xlim", [0 100], "ytick", 1:2, "yticklabel", modelo.clases, "ylim", [0.4 2.6]);
xlabel(h.ax_prob, "probabilidad final (%)");

% ---------- Campanas de Gauss ----------
pg = uipanel("parent", fig, "title", "Campanas de Gauss del modelo", "units", "normalized", "position", [0.694 0.52 0.294 0.375], ...
             "backgroundcolor", blanco, "fontsize", 11, "fontweight", "bold", "foregroundcolor", texto);
h.sel_carac = uicontrol("parent", pg, "style", "popupmenu", "string", modelo.nombres, "value", 4, "units", "normalized", ...
          "position", [0.12 0.90 0.8 0.08], "fontsize", 10, "backgroundcolor", [0.98 0.97 1], ...
          "foregroundcolor", texto, "callback", @boton_carac);
h.ax_campana = axes("parent", pg, "position", [0.12 0.17 0.82 0.65]);

% ---------- Tabla de caracteristicas ----------
pv = uipanel("parent", fig, "title", "Características y P(x | clase)", "units", "normalized", "position", [0.212 0.02 0.43 0.49], ...
             "backgroundcolor", blanco, "fontsize", 11, "fontweight", "bold", "foregroundcolor", texto);
h.tabla = uitable("parent", pv, "units", "normalized", "position", [0.02 0.03 0.96 0.94], ...
          "rowname", modelo.nombres, "columnname", {"Valor", "Media Sano", "Media ELA", "P(x|Sano)", "P(x|ELA)"}, ...
          "data", repmat({"-"}, 6, 5), "columnwidth", {78, 82, 78, 78, 78}, "fontsize", 10);

% ---------- Matrices de confusion ----------
pm1 = uipanel("parent", fig, "title", "Confusión - Prueba", "units", "normalized", "position", [0.655 0.02 0.163 0.49], ...
              "backgroundcolor", blanco, "fontsize", 10, "fontweight", "bold", "foregroundcolor", texto);
h.ax_conf_p = axes("parent", pm1, "position", [0.2 0.2 0.72 0.62]);
dibujar_confusion(h.ax_conf_p, ev.conf_prueba, ev.acc_prueba, "Prueba");
pm2 = uipanel("parent", fig, "title", "Confusión - Entrenamiento", "units", "normalized", "position", [0.825 0.02 0.163 0.49], ...
              "backgroundcolor", blanco, "fontsize", 10, "fontweight", "bold", "foregroundcolor", texto);
h.ax_conf_e = axes("parent", pm2, "position", [0.2 0.2 0.72 0.62]);
dibujar_confusion(h.ax_conf_e, ev.conf_entren, ev.acc_entren, "Entren.");

% guardamos todo dentro de la ventana para usarlo en los botones
setappdata(fig, "h", h);
setappdata(fig, "modelo", modelo);
setappdata(fig, "datos", datos);
setappdata(fig, "persona", []);

% empieza mostrando CT004, igual que el Excel
boton_clasificar(h.edit_id, []);
