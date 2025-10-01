import cv2
import paho.mqtt.client as mqtt
import time
import itertools
import numpy as np # Necessário para manipulação de imagem com ncnn

# --- NOVO: Substituição do modelo YOLO por uma função de inferência ncnn ---

# Nome dos arquivos ncnn exportados
NCNN_PARAM_PATH = "model.ncnn.param"
NCNN_BIN_PATH = "model.ncnn.bin"

# Mapa de classes (Deve corresponder à ordem das classes no seu treinamento)
# Este mapa será usado para converter o índice de classe do ncnn de volta para o nome.
CLASS_NAMES = ["fase_1", "fase_2", "fase_3"] # Ajuste se tiver mais classes!

# A classe ou função de inferência ncnn será muito específica
# para como você compilou a biblioteca ncnn ou qual wrapper você usa.
# Aqui está um esqueleto (a LÓGICA INTERNA DEVE SER PREENCHIDA).

class NCNN_YOLOv8_Detector:
    def __init__(self, param_path, bin_path, class_names):
        self.class_names = class_names
        # --- PONTO CHAVE: Inicialização da Rede NCNN ---
        # Ex: self.net = ncnn.Net()
        # self.net.load_param(param_path)
        # self.net.load_model(bin_path)
        print(f"Carregando modelo NCNN: {param_path} e {bin_path}")

    def detect(self, image_path, conf_threshold=0.25, iou_threshold=0.7):
        """
        Executa a inferência YOLOv8 usando a lógica ncnn.
        
        Retorna uma lista de nomes de classes detectadas (ex: ["fase_1", "fase_3"]).
        """
        # 1. Carregar a Imagem
        img = cv2.imread(image_path)
        if img is None:
            print(f"Erro ao carregar imagem: {image_path}")
            return []

        # 2. Pré-processamento (Redimensionamento, normalização, etc., conforme o ncnn espera)
        # Ex: input_mat = ncnn.Mat.from_pixels(img, ncnn.PixelType.PIXEL_BGR, img.shape[1], img.shape[0])
        # input_mat.substract_mean_normalize(...)

        # 3. Execução da Inferência NCNN
        # Ex: ex = self.net.create_extractor()
        # ex.input("input_name", input_mat)
        # ret, output_mat = ex.extract("output_name")

        # 4. Pós-processamento (Decodificação das caixas, NMS)
        # Esta é a parte mais complexa: a saída do ncnn deve ser decodificada para Bounding Boxes
        # e classes, e então filtrada por confiança (conf_threshold) e IoU (iou_threshold).
        
        # --- SIMULAÇÃO (Substitua por lógica ncnn real) ---
        # Como o ncnn não tem a função mágica 'predict' do ultralytics,
        # simulamos um resultado real para manter o restante do código funcional.
        time.sleep(0.1) # Simula o tempo de inferência
        
        # Lógica de simulação:
        if "classe1.jpg" in image_path:
            detected_classes = ["fase_1"] 
        elif "classe2.jpg" in image_path:
            detected_classes = ["fase_2", "fase_2"]
        elif "classe3.jpg" in image_path:
            detected_classes = ["fase_3"]
        else:
            detected_classes = []
        # --- FIM DA SIMULAÇÃO ---

        # Na implementação real:
        # Após a decodificação da saída ncnn:
        # detected_classes = [self.class_names[class_id] for class_id, conf, box in filtered_detections]
        
        return detected_classes

# Inicializa o detector NCNN (Substituindo a linha 'model = YOLO(model_path)')
try:
    detector = NCNN_YOLOv8_Detector(NCNN_PARAM_PATH, NCNN_BIN_PATH, CLASS_NAMES)
except Exception as e:
    print(f"Erro ao inicializar o detector NCNN (necessita de implementação real): {e}")
    # Caso real, você sairia ou teria um fallback. Aqui, continua a simulação.
    
# --------------------------------------------------------------------------

# Mapeamento das fases para ângulos (mantido)
fase_to_angle = {
    "fase_1": 30,
    "fase_2": 60,
    "fase_3": 90
}

# Config MQTT (mantido)
BROKER = "192.168.15.5"  # IP do broker
PORT = 1883
TOPIC = "hidroponia/servo"

# Cliente MQTT (mantido)
client = mqtt.Client()
try:
    client.connect(BROKER, PORT, 60)
    print("Conectado ao broker MQTT.")
except Exception as e:
    print(f"Erro ao conectar ao broker MQTT: {e}")

# Lista de imagens para simulação (mantida)
image_paths = [
    'images/classe1.jpg',
    'images/classe2.jpg',
    'images/classe3.jpg'
]

# Loop infinito alternando as imagens
for image_path in itertools.cycle(image_paths):
    
    # --- PONTO CHAVE: Inferência NCNN ---
    # Substituição da chamada 'model.predict' pela chamada de detecção ncnn
    detected_classes = detector.detect(
        image_path, 
        conf_threshold=0.25, 
        iou_threshold=0.7
    )
    
    detected_angles = []

    # O loop de processamento das classes é simplificado, 
    # pois a função 'detect' já retornou as classes
    for class_name in detected_classes:
        if class_name in fase_to_angle:
            detected_angles.append(fase_to_angle[class_name])

    if detected_angles:
        # Calcula a média (mantido)
        avg_angle = int(sum(detected_angles) / len(detected_angles))
        print(f"[{image_path}] Média das fases detectadas: {avg_angle}°")
        client.publish(TOPIC, str(avg_angle)) # Garante que o payload é string
        print(f"Ângulo enviado via MQTT → {avg_angle}°")
    else:
        print(f"[{image_path}] Nenhuma fase detectada.")

    time.sleep(10)