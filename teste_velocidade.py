import cv2
import time
import numpy as np
import itertools
from statistics import mean

# --- CONFIGURAÇÕES ---
# Nome dos arquivos ncnn exportados
NCNN_PARAM_PATH = "model.ncnn.param"
NCNN_BIN_PATH = "model.ncnn.bin"

# Mapa de classes
CLASS_NAMES = ["fase_1", "fase_2", "fase_3"]

# Lista de imagens para simulação (ajuste os caminhos conforme necessário)
# Certifique-se de que essas imagens realmente existam para o carregamento do cv2 não falhar.
IMAGE_PATHS = [
    'images/classe1.jpg',
    'images/classe2.jpg',
    'images/classe3.jpg',
    # Adicione mais imagens ou use uma que você saiba que está presente
    # Ex: 'test_image.jpg'
]

# Número de vezes que cada imagem será processada para uma média mais confiável
NUM_ITERATIONS_PER_IMAGE = 50

# --- CLASSE DE DETECÇÃO (Mínima Abstração Necessária) ---

class NCNN_YOLOv8_Detector:
    """
    Classe esqueleto para simular a inferência NCNN.
    O 'time.sleep(0.1)' original foi removido para medir o tempo REAL da sua implementação.
    """
    def __init__(self, param_path, bin_path, class_names):
        self.class_names = class_names
        # --- PONTO CHAVE: Inicialização da Rede NCNN (Substitua a Simulação) ---
        # Ex: self.net = ncnn.Net()
        # self.net.load_param(param_path)
        # self.net.load_model(bin_path)
        print(f"Carregando modelo NCNN: {param_path} e {bin_path}")
        # AQUI VOCÊ DEVE TER A LÓGICA DE INICIALIZAÇÃO REAL DO NCNN

    def detect(self, image_path, conf_threshold=0.25, iou_threshold=0.7):
        """
        Executa a inferência. O tempo desta função é o que será medido.
        """
        # 1. Carregar a Imagem
        img = cv2.imread(image_path)
        if img is None:
            # Não use 'print' dentro do loop de benchmark. Use um raise ou log.
            # No contexto de um benchmark, falhar a inferência não é bom.
            return [] 

        # 2. Pré-processamento
        # Ex: input_mat = ncnn.Mat.from_pixels(...)
        
        # 3. Execução da Inferência NCNN
        # Ex: ex = self.net.create_extractor()
        # ex.input(...)
        # ret, output_mat = ex.extract(...)

        # 4. Pós-processamento
        
        # --- LÓGICA DE SIMULAÇÃO (Remova quando implementar o NCNN real) ---
        # Simula um resultado para que o benchmark não falhe, mas o tempo medido será 
        # o da sua implementação REAL de 1, 2, 3 e 4.
        if "classe1.jpg" in image_path:
            return ["fase_1"] 
        elif "classe2.jpg" in image_path:
            return ["fase_2", "fase_2"]
        elif "classe3.jpg" in image_path:
            return ["fase_3"]
        else:
            return []
        # --- FIM DA LÓGICA DE SIMULAÇÃO ---


# --- INICIALIZAÇÃO E TESTE DE VELOCIDADE ---

# Inicializa o detector
try:
    detector = NCNN_YOLOv8_Detector(NCNN_PARAM_PATH, NCNN_BIN_PATH, CLASS_NAMES)
except Exception as e:
    print(f"Erro ao inicializar o detector (Verifique a implementação do NCNN): {e}")
    # Se falhar, é melhor não continuar o teste.
    exit()

print("-" * 50)
print(f"INICIANDO BENCHMARK DE VELOCIDADE DE INFERÊNCIA ({NUM_ITERATIONS_PER_IMAGE}x por imagem)")
print("-" * 50)

# Lista para armazenar todos os tempos de inferência (em segundos)
all_inference_times = []

for image_path in IMAGE_PATHS:
    
    inference_times_for_image = []
    
    # Pré-aquecimento: Executa uma vez sem medir para garantir que caches ou otimizações iniciais
    # não influenciem a primeira medição real.
    detector.detect(image_path)
    
    print(f"\nTestando: {image_path}")

    for i in range(NUM_ITERATIONS_PER_IMAGE):
        
        start_time = time.time()
        
        # --- PONTO CHAVE DA MEDIÇÃO ---
        detector.detect(image_path)
        
        end_time = time.time()
        
        elapsed_time = end_time - start_time
        inference_times_for_image.append(elapsed_time)
        all_inference_times.append(elapsed_time)
        
        # Opcional: Mostrar progresso
        # print(f"  → Iteração {i+1}: {elapsed_time*1000:.2f} ms")

    # Cálculos estatísticos para a imagem
    avg_time_ms = mean(inference_times_for_image) * 1000
    fps_for_image = 1 / mean(inference_times_for_image)
    
    print(f"--- RESULTADO PARA {image_path} ---")
    print(f"  Média de Tempo de Inferência: {avg_time_ms:.2f} ms")
    print(f"  Taxa de Quadros Estimada (FPS): {fps_for_image:.2f}")

# --- RESULTADO GERAL ---
if all_inference_times:
    
    avg_total_time_ms = mean(all_inference_times) * 1000
    fps_total = 1 / mean(all_inference_times)
    
    print("\n" + "=" * 50)
    print("RESUMO GERAL DO BENCHMARK")
    print("=" * 50)
    print(f"Total de Inferências Medidas: {len(all_inference_times)}")
    print(f"Média Geral de Tempo de Inferência: {avg_total_time_ms:.2f} ms")
    print(f"Média Geral de Taxa de Quadros (FPS): {fps_total:.2f}")
else:
    print("\n" + "=" * 50)
    print("Nenhuma inferência foi medida. Verifique os caminhos das imagens.")
    print("=" * 50)