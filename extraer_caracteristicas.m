clc; clear all; close all;

pkg load io

% carpeta donde estan los audios y el Excel de la base
carpeta = 'vocales';
if ~exist(fullfile(carpeta, 'VOC-ALS.xlsx'), 'file')
  carpeta = '.';                        % si no hay carpeta "vocales", se buscan aqui mismo
end
if ~exist(fullfile(carpeta, 'VOC-ALS.xlsx'), 'file')
  error('No se encontro VOC-ALS.xlsx ni en la carpeta "vocales" ni en la carpeta actual');
end

vocales = {'A', 'E', 'I', 'O', 'U'};    % vocales sostenidas
silabas = {'PA', 'TA', 'KA'};           % repeticion de silabas
habla_max = 3;                          % ELA con habla <= 3 (habla afectada)

% Pacientes de PRUEBA (los mismos 30 de los Excel); todos los demas son de entrenamiento
prueba = {'CT013','CT014','CT015','CT018','CT021','CT023','CT026','CT030','CT038','CT043', ...
          'CT057','CT058','CT059','CT063','CT065','CT067','PZ001','PZ007','PZ010','PZ013', ...
          'PZ021','PZ024','PZ037','PZ058','PZ069','PZ088','PZ090','PZ104','PZ111','PZ112'};;


%  FUNCIONES

% saca una columna del Excel por su nombre (los "-" se vuelven NaN)
function v = columna(tabla, enc, nombre)
  j = find(strcmp(enc, nombre), 1);
  if isempty(j), error('No se encontro la columna %s', nombre); end
  v = nan(size(tabla,1), 1);
  for i = 1:size(tabla,1)
    x = tabla{i,j};
    if isnumeric(x) && ~isempty(x), v(i) = x; end
  end
end

% promedio de una medida de Praat en varias tareas (ej. las 5 vocales)
function m = promedio(tabla, enc, base, tareas)
  m = zeros(size(tabla,1), 1);
  for k = 1:numel(tareas)
    m = m + columna(tabla, enc, [base '_' tareas{k}]);
  end
  m = m / numel(tareas);
end

% picos de la envolvente de energia (cada pico = una silaba)
function picos = buscar_picos(e, umbral, dist)
  % maximos locales arriba del umbral
  cand = find(e(2:end-1) > e(1:end-2) & e(2:end-1) >= e(3:end) & e(2:end-1) > umbral) + 1;
  % del mas alto al mas bajo; se descarta un pico si esta a menos de "dist"
  % muestras de otro pico mas alto que ya se eligio
  [~, orden] = sort(e(cand), 'descend');
  cand = cand(orden);
  picos = [];
  for k = 1:numel(cand)
    if all(abs(picos - cand(k)) >= dist)
      picos(end+1) = cand(k);
    end
  end
  picos = sort(picos);
end

% irregularidad silabica de un audio de PA, TA o KA
function cv = irregularidad(y, fs)
  y = mean(y, 2);                                       % mono
  y = y / max(abs(y));                                  % normalizar amplitud
  win = round(0.01*fs);                                 % ventana de 10 ms
  e = sqrt(conv(y.^2, ones(win,1)/win, 'same'));        % envolvente de energia (RMS)
  e = conv(e, ones(5*win,1)/(5*win), 'same');           % suavizado de 50 ms
  picos = buscar_picos(e, 0.15*max(e), round(0.08*fs)); % silabas: > 15% del maximo, separadas > 80 ms
  t = diff(picos) / fs;                                 % tiempo entre silabas (s)
  if numel(t) > 1
    cv = std(t, 1) / mean(t);                           % desviacion / promedio
  else
    cv = NaN;
  end
end


%  1) LEER EL EXCEL DE LA BASE

disp('Leyendo VOC-ALS.xlsx ...');
[~, ~, raw] = xlsread(fullfile(carpeta, 'VOC-ALS.xlsx'), 'VOC-ALS_Data');
fila_enc = find(strcmp(raw(:,1), 'ID'), 1);            % fila de encabezados
enc   = raw(fila_enc, :);
tabla = raw(fila_enc+1:end, :);
tabla = tabla(cellfun(@ischar, tabla(:,1)), :);         % quita filas vacias

ids       = tabla(:,1);
categoria = tabla(:, find(strcmp(enc, 'Category'), 1));
habla     = columna(tabla, enc, 'ALSFRS-R_SpeechSubscore');


%  2) ELEGIR PACIENTES: sanos + ELA con habla afectada

es_sano = strcmp(categoria, 'HC');
es_ela  = strcmp(categoria, 'ALS') & habla <= habla_max;
idx = find(es_sano | es_ela);
fprintf('Sanos: %d   ELA con habla <= %d: %d\n', sum(es_sano), habla_max, sum(es_ela));

% medidas de Praat (promedios)
desvF0_v = promedio(tabla, enc, 'stdevF0Hz',   vocales);
desvF0_s = promedio(tabla, enc, 'stdevF0Hz',   silabas);
jitter_v = promedio(tabla, enc, 'localJitter', vocales);
HNR_v    = promedio(tabla, enc, 'HNR',         vocales);


%  3) CARACTERISTICAS DE LOS AUDIOS (solo de los pacientes elegidos)

disp('Leyendo audios ...');
n = numel(ids);
duracion = nan(n,1);
irreg    = nan(n,1);
for q = 1:numel(idx)
  i = idx(q);
  d = [];                                               % duracion: promedio de las 5 vocales
  for k = 1:numel(vocales)
    archivo = fullfile(carpeta, sprintf('%s_phonation%s.wav', ids{i}, vocales{k}));
    if exist(archivo, 'file')
      info = audioinfo(archivo);
      d(end+1) = info.TotalSamples / info.SampleRate;
    end
  end
  if ~isempty(d), duracion(i) = mean(d); end

  c = [];                                               % irregularidad: promedio de PA, TA y KA
  for k = 1:numel(silabas)
    archivo = fullfile(carpeta, sprintf('%s_rhythm%s.wav', ids{i}, silabas{k}));
    if exist(archivo, 'file')
      [y, fs] = audioread(archivo);
      c(end+1) = irregularidad(y, fs);
    end
  end
  c = c(~isnan(c));
  if ~isempty(c), irreg(i) = mean(c); end

  if mod(q, 20) == 0, fprintf('  %d de %d pacientes\n', q, numel(idx)); end
end


%  4) GUARDAR

% orden: sanos de entrenamiento, ELA de entrenamiento, sanos de prueba, ELA de prueba
es_prueba = ismember(ids, prueba);
grupos = {es_sano & ~es_prueba, es_ela & ~es_prueba, es_sano & es_prueba, es_ela & es_prueba};

fid = fopen('caracteristicas_ELA.csv', 'w');
fprintf(fid, 'ID,clase,entrenamiento,habla,desvF0_vocales_Hz,desvF0_silabas_Hz,jitter_vocales,HNR_vocales_dB,duracion_vocal_s,irregularidad_silabas\n');
for g = 1:4
  for i = find(grupos{g})'
    fprintf(fid, '%s,%d,%d,%g,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g\n', ids{i}, es_ela(i), ~es_prueba(i), ...
            habla(i), desvF0_v(i), desvF0_s(i), jitter_v(i), HNR_v(i), duracion(i), irreg(i));
  end
end
fclose(fid);
disp('Listo: se guardo caracteristicas_ELA.csv');
disp('  clase: 1 = ELA, 0 = Sano      entrenamiento: 1 = entrenamiento, 0 = prueba');
