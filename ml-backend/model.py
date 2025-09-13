import torch
import logging
import cv2
from PIL import Image
import numpy as np
from flask import Flask, request, jsonify
import io
import requests
import os
from ultralytics import YOLO
import urllib.parse

app = Flask(__name__)
logging.basicConfig(level=logging.INFO)

class YOLOSegmentationModel:
    def __init__(self):
        # Принудительно используем CPU
        self.device = torch.device('cpu')
        logging.info(f"Using device: {self.device} (forced CPU due to CUDA compatibility issues)")
        
        self.class_names = {
            0: "vagon",
            1: "vagon group", 
            2: "locomotive",
            3: "Rails",
            4: "locomotive_face"
        }
        
        self.model = self.load_model()
        self.label_studio_host = os.getenv('LABEL_STUDIO_HOST', 'http://label-studio:8080')
        
    def load_model(self):
        try:
            logging.info("Loading YOLO segmentation model...")
            model_path = os.getenv('MODEL_FILE', '/app/best11n_vag_seg_20250830.pt')
            model = YOLO(model_path)
            model.to(self.device)
            logging.info("YOLO model loaded successfully")
            return model
        except Exception as e:
            logging.error(f"Error loading YOLO model: {e}")
            raise
    
    def get_class_name(self, class_id):
        return self.class_names.get(class_id, f"class_{class_id}")
    
    def get_image_from_label_studio(self, image_path):
        """Получение изображения из Label Studio"""
        try:
            logging.info(f"Trying to access image: {image_path}")
            
            # Парсим путь: /data/upload/1/filename.jpg
            path_parts = image_path.split('/')
            if len(path_parts) >= 5 and path_parts[1] == 'data' and path_parts[2] == 'upload':
                folder_id = path_parts[3]  # '1' 
                filename = path_parts[4]   # имя файла
            else:
                # Если путь другой структуры, используем базовое имя
                filename = os.path.basename(image_path)
                folder_id = '1'  # по умолчанию первая папка
                
            logging.info(f"Folder ID: {folder_id}, Filename: {filename}")
            
            # Пробуем найти файл в различных локациях
            possible_paths = [
                # Правильный путь с folder_id
                f"/label-studio-data/media/upload/{folder_id}/{filename}",
                f"/label-studio-data/data/upload/{folder_id}/{filename}",
                
                # Также пробуем другие возможные пути
                f"/label-studio-data/media/upload/{filename}",
                f"/label-studio-data/data/upload/{filename}",
                f"/label-studio-data/upload/{folder_id}/{filename}",
                f"/label-studio-data/upload/{filename}",
                
                # Оригинальный путь (на случай если volume настроен иначе)
                image_path,
            ]
            
            for path in possible_paths:
                logging.info(f"Trying path: {path}")
                if os.path.exists(path):
                    logging.info(f"Found image at: {path}")
                    return Image.open(path).convert('RGB')
            
            # Посмотрим что actually находится в папке upload/1/
            upload_dir = f"/label-studio-data/media/upload/{folder_id}"
            if os.path.exists(upload_dir):
                try:
                    files = os.listdir(upload_dir)
                    logging.info(f"Files in {upload_dir}: {files}")
                    
                    # Если файл есть но под другим именем
                    matching_files = [f for f in files if filename in f]
                    if matching_files:
                        actual_filename = matching_files[0]
                        actual_path = f"{upload_dir}/{actual_filename}"
                        logging.info(f"Found similar file: {actual_path}")
                        return Image.open(actual_path).convert('RGB')
                        
                except Exception as e:
                    logging.info(f"Cannot list {upload_dir}: {e}")
            
            raise FileNotFoundError(f"Image {filename} not found in folder {folder_id}")
                
        except Exception as e:
            logging.error(f"Error getting image: {e}")
            raise
    
    def predict_image(self, image_url):
        try:
            logging.info(f"Processing image: {image_url}")
            
            # Загрузка изображения
            if image_url.startswith(('http://', 'https://')):
                # Внешний URL
                response = requests.get(image_url, timeout=30)
                image = Image.open(io.BytesIO(response.content)).convert('RGB')
            elif image_url.startswith('/data/'):
                # Локальный путь Label Studio - получаем через HTTP
                image = self.get_image_from_label_studio(image_url)
            else:
                # Прямой путь к файлу (если доступно)
                image = Image.open(image_url).convert('RGB')
            
            original_width, original_height = image.size
            logging.info(f"Image size: {original_width}x{original_height}")
            
            # Конвертируем в numpy array для YOLO
            image_np = np.array(image)
            
            # Предсказание с YOLO
            results = self.model(image_np, conf=0.3, verbose=False)
            
            predictions = []
            
            for result in results:
                # Обработка bounding boxes
                if result.boxes is not None and len(result.boxes) > 0:
                    boxes = result.boxes.xyxy.cpu().numpy()
                    confidences = result.boxes.conf.cpu().numpy()
                    class_ids = result.boxes.cls.cpu().numpy().astype(int)
                    
                    for box, confidence, class_id in zip(boxes, confidences, class_ids):
                        x1, y1, x2, y2 = box
                        
                        result_data = {
                            'from_name': 'label',
                            'to_name': 'image',
                            'type': 'rectanglelabels',
                            'value': {
                                'x': float((x1 / original_width) * 100),
                                'y': float((y1 / original_height) * 100),
                                'width': float(((x2 - x1) / original_width) * 100),
                                'height': float(((y2 - y1) / original_height) * 100),
                                'rotation': 0,
                                'rectanglelabels': [self.get_class_name(class_id)]
                            },
                            'score': float(confidence)
                        }
                        predictions.append(result_data)
                        logging.info(f"Detected: {self.get_class_name(class_id)} with confidence {confidence:.2f}")
                
                # Обработка segmentation masks
                if result.masks is not None and len(result.masks) > 0:
                    masks = result.masks.data.cpu().numpy()
                    mask_class_ids = result.boxes.cls.cpu().numpy().astype(int) if result.boxes is not None else [0] * len(masks)
                    
                    for mask, class_id in zip(masks, mask_class_ids):
                        mask = (mask > 0.5).astype(np.uint8) * 255
                        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        
                        for contour in contours:
                            if cv2.contourArea(contour) > 50:
                                polygon_points = []
                                for point in contour:
                                    x = float((point[0][0] / mask.shape[1]) * 100)
                                    y = float((point[0][1] / mask.shape[0]) * 100)
                                    polygon_points.append([round(x, 2), round(y, 2)])

                                # LS ожидает минимум 3 точки => >= 3 пар
                                if len(polygon_points) >= 3:
                                    result_data = {
                                        'from_name': 'label',
                                        'to_name': 'image',
                                        'type': 'polygonlabels',
                                        'value': {
                                            'points': polygon_points,                    # список пар
                                            'polygonlabels': [self.get_class_name(class_id)]
                                        },
                                        'score': 0.8                                     # можно score, а не confidence
                                    }
                                    predictions.append(result_data)

            
            logging.info(f"Total predictions: {len(predictions)}")
            return predictions
            
        except Exception as e:
            logging.error(f"Error processing image: {e}")
            import traceback
            logging.error(traceback.format_exc())
            return []

# Инициализация модели
model = YOLOSegmentationModel()

@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        "status": "UP", 
        "device": str(model.device),
        "cuda_available": torch.cuda.is_available()
    })

from flask import Flask, request, jsonify, Response
import json

def make_single_prediction(image_url: str):
    preds = model.predict_image(image_url)  # список аннотаций для ОДНОГО таска
    return {
        "result": preds,                          # аннотации внутри элемента
        "score": 0.95 if preds else 0.0,
        "model_version": "yolo_segmentation_v1"
    }

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        logging.info(f"[ML] /predict payload type: {type(data).__name__}")

        def wrap_batch(items):
            # ВАЖНО: ВСЕГДА вернуть ОБЪЕКТ с 'results': [...]
            resp = {"results": items, "model_version": "yolo_segmentation_v1"}
            logging.info(f"[ML] respond(batch) n={len(items)}, keys_top={list(resp.keys())}")
            return jsonify(resp), 200

        if not data:
            return wrap_batch([])

        # A) {"tasks":[...]} — батч
        if isinstance(data, dict) and isinstance(data.get('tasks'), list):
            out = []
            for t in data['tasks']:
                image = t.get('data', {}).get('image') if isinstance(t, dict) else None
                out.append(make_single_prediction(image) if image else {
                    "result": [], "score": 0.0, "model_version": "yolo_segmentation_v1"
                })
            return wrap_batch(out)

        # B) Одиночный объект {"data":{"image":"..."}}
        if isinstance(data, dict) and isinstance(data.get('data'), dict):
            image = data['data'].get('image')
            one = make_single_prediction(image) if image else {
                "result": [], "score": 0.0, "model_version": "yolo_segmentation_v1"
            }
            return wrap_batch([one])

        # C) Массив объектов — тоже батч
        if isinstance(data, list):
            out = []
            for item in data:
                image = item.get('data', {}).get('image') if isinstance(item, dict) else None
                out.append(make_single_prediction(image) if image else {
                    "result": [], "score": 0.0, "model_version": "yolo_segmentation_v1"
                })
            return wrap_batch(out)

        return wrap_batch([])

    except Exception as e:
        logging.exception("[ML] predict failed")
        # Даже при ошибке вернём корректный batch-формат
        return jsonify({"results": [], "model_version": "yolo_segmentation_v1", "error": str(e)}), 200

@app.route('/setup', methods=['POST'])
def setup():
    return jsonify({"status": "OK"})

@app.route('/is_training', methods=['GET'])
def is_training():
    return jsonify({"is_training": False})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=9090, debug=False)