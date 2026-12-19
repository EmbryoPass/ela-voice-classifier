clc; close all; clear all;
% Probar UN paciente con la red ya entrenada (primero correr Entrenamiento_ANN_ELA.m)
load('red_ELA8282.mat')

function A = softmax(Z)
  expZ = exp(Z - max(Z, [], 1));
  A = expZ ./ sum(expZ, 1);
end

% ID del paciente a probar (cualquiera de caracteristicas_ELA.csv)
id = 'PZ010';

% buscar al paciente en el archivo de caracteristicas
datos = dlmread('caracteristicas_ELA.csv', ',', 1, 1);
fid = fopen('caracteristicas_ELA.csv'); fgetl(fid);
ids = {};
while true
  l = fgetl(fid);
  if ~ischar(l), break; end
  c = strsplit(l, ',');  ids{end+1} = c{1};
end
fclose(fid);
k = find(strcmp(ids, id));
if isempty(k), error('No se encontro el ID %s', id); end

% Vector del paciente (6 valores): Desv.F0 vocales, Desv.F0 silabas, Jitter, HNR, Duracion, Irregularidad
V = datos(k, 4:9);
V(1:3) = log(V(1:3));               % logaritmo, igual que en el entrenamiento

%Normalización (con el min y max de entrenamiento guardados en la red)
Dato_norm = ((red.ymax-red.ymin)*(V-red.valMin))./(red.valMax-red.valMin) + red.ymin;

Z1 = red.W1 * Dato_norm' + red.b1;  % Capa oculta (preactivación)
A1 = tanh(Z1);                      % Activación (tangente hiperbólica)
Z2 = red.W2 * A1 + red.b2;          % Capa de salida (preactivación)
A2 = softmax(Z2)                    % A2(1) = ELA, A2(2) = Sano

if datos(k, 1) == 1, real = 'ELA'; else real = 'Sano'; end
fprintf('Paciente %s (clase real: %s)\n', id, real);
if A2(1) > A2(2)
  disp('Resultado: ELA');
else
  disp('Resultado: Sano');
end
