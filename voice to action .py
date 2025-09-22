import numpy as np
import tensorflow as tf
from PIL import Image
import speech_recognition as sr
import spacy
import pygame
import sys
import time
import threading
from ultralytics import YOLO
 
 # Import necessary libraries for image processing and voice recognition

tensorflow_model_path = r"C:\Users\Erf\Downloads\final real voice detection for classification pics\image_classification_model"
model = tf.saved_model.load(tensorflow_model_path)

threshold = 0.6

with open(r'C:\Users\Salehi\Desktop\projects\classification\archive (1)\list.txt', 'r') as f:
    class_names = f.readlines()
class_names = [class_name.strip() for class_name in class_names]  

recognizer = sr.Recognizer()
nlp = spacy.load("en_core_web_sm")  

yolo_model = YOLO('yolov5s.pt') 

image_paths = [
    r"C:/Users/Erf/Documents/XO game/image1.jpg",
    r"C:/Users/Erf/Documents/XO game/image2.jpg",
    r"C:/Users/Erf/Documents/XO game/image3.jpg",
    r"C:/Users/Erf/Documents/XO game/image4.jpg",
    r"C:/Users/Erf/Documents/XO game/image5.jpg",
    r"C:/Users/Erf/Documents/XO game/image6.jpg",
    r"C:/Users/Erf/Documents/XO game/image7.jpg",
    r"C:/Users/Erf/Documents/XO game/image8.jpg",
    r"C:/Users/Erf/Documents/XO game/image9.jpg",
    r"C:/Users/Erf/Documents/XO game/image10.jpg",
    r"C:/Users/Erf/Documents/XO game/image11.jpg",
    r"C:/Users/Erf/Documents/XO game/image12.jpg",
]

images = []
for path in image_paths:
    try:
        img = pygame.image.load(path)
        images.append(pygame.transform.scale(img, (100, 100)))
    except pygame.error:
        print(f"Error loading image: {path}")

dynamic_label_map = {}

animal_labels = [
    'dog', 'cat', 'bird', 'horse', 'elephant', 'giraffe', 'cow', 'lion', 'tiger', 'wolf',
    'bear', 'panda', 'rabbit', 'kangaroo', 'elephant', 'zebra', 'koala', 'duck', 'goat', 'sheep',
    'donkey', 'camel', 'penguin', 'parrot', 'owl', 'frog', 'monkey', 'chimpanzee', 'gorilla', 'squirrel',
    'crocodile', 'snake', 'fish', 'whale', 'shark', 'dolphin', 'seal', 'bat', 'hamster', 'guinea pig',
    'turtle', 'snail', 'octopus', 'scorpion', 'lobster', 'bee', 'ant', 'mosquito', 'butterfly', 'ladybug',
    'firefly', 'worm', 'fly', 'grasshopper', 'crab', 'jellyfish', 'starfish'
]

rows, cols = 3, 4
padding = 50
grid = []

# Initialize the grid for image placement
for idx, path in enumerate(image_paths):
    x = padding + (idx % cols) * (100 + padding)
    y = padding + (idx // cols) * (100 + padding)
    grid.append({"id": idx + 1, "image": images[idx], "pos": (x, y), "rotation": 0, "deleted": False})

pygame.init()

width, height = 800, 600
screen = pygame.display.set_mode((width, height))
pygame.display.set_caption("Interactive Grid of Images")

WHITE = (255, 255, 255)
HOVER_COLOR = (200, 200, 0)  

threshold = 0.6

with open(r'C:\Users\Salehi\Desktop\projects\classification\archive (1)\list.txt', 'r') as f:
    class_names = f.readlines()
class_names = [class_name.strip() for class_name in class_names]  

def predict_with_tensorflow(image_path):
    image = Image.open(image_path)
    image = image.resize((224, 224))  
    image_array = np.array(image)
    image_array = image_array.astype(np.float32) / 255.0  
    image_array = np.expand_dims(image_array, axis=0)  
    infer = model.signatures["serving_default"]
    prediction = infer(tf.convert_to_tensor(image_array))
    prediction_array = prediction['dense_1']
    confidence = np.max(prediction_array)
    predicted_class_index = np.argmax(prediction_array, axis=-1)[0] 
    if confidence >= threshold:
        return class_names[predicted_class_index], confidence
    else:
        return None, confidence

def predict_with_yolo(image_path):
    results = yolo_model.predict(source=image_path, conf=0.6)  
    if results[0].boxes:
        label = results[0].names[int(results[0].boxes[0].cls)]
        return label
    return "None"
def predict_with_yolo(image_path):
   # Predicts the label for a given image using the YOLO model as a fallback.
    
    results = yolo_model.predict(source=image_path, conf=0.6)  

    # This loads my trained TensorFlow model so I can classify images.
    if results[0].boxes:
        label = results[0].names[int(results[0].boxes[0].cls)]
        return label

    # Set up voice recognizer and NLP for understanding spoken commands.
    return "None"


def classify_image(image_path):
    label, confidence = predict_with_tensorflow(image_path)
    if label is not None:
        return f"TensorFlow Prediction: {label} (Confidence: {confidence:.2f})"
    else:
        label = predict_with_yolo(image_path)
        return f"YOLO Prediction: {label}"

SUPPORTED_ACTIONS = {
    "delete": ["remove", "omit", "erase", "discard", "eliminate"],
    "swap": ["exchange", "switch", "interchange", "trade"],
    "rotate": ["turn", "spin", "revolve"],
    "classify": ["classify", "predict", "label", "identify", "classify my images"]
}


    # List of animal names to help sort animal images first.
selected = None

        # This function tries to classify an image using TensorFlow.

def draw_images():
    for cell in grid:
        if cell["deleted"] or not cell["image"]:
            continue
        x, y = cell["pos"]
        rotated_image = pygame.transform.rotate(cell["image"], cell["rotation"])
        rect = rotated_image.get_rect(topleft=(x, y))
        screen.blit(rotated_image, rect.topleft)
        if rect.collidepoint(pygame.mouse.get_pos()):
            pygame.draw.rect(screen, HOVER_COLOR, rect, 5)


def get_clicked_image(mouse_pos):
    for cell in grid:
        if cell["deleted"] or not cell["image"]:
            continue
        x, y = cell["pos"]
        rect = pygame.Rect(x, y, 100, 100)
        if rect.collidepoint(mouse_pos):
            return cell
    return None


def perform_action(action, targets):
    global selected
    if action == "delete":
        for target in targets:
            for cell in grid:
                if cell["id"] == target:
                    cell["deleted"] = True
                    print(f"Deleted image {target}")
    elif action == "swap":
        if len(targets) < 2:
            print("Swap action requires two objects.")
            return
        target_cells = [cell for cell in grid if cell["id"] in targets]
        if len(target_cells) == 2:

    # This function does whatever action the user asked for (delete, swap, etc).
            target_cells[0]["pos"], target_cells[1]["pos"] = target_cells[1]["pos"], target_cells[0]["pos"]
            print(f"Swapped images {targets[0]} and {targets[1]}")
        else:
            print("Could not find one or both targets for swapping.")
    elif action == "rotate":
        for target in targets:
            for cell in grid:
                if cell["id"] == target:
                    cell["rotation"] = (cell["rotation"] + 90) % 360
                    print(f"Rotated image {target}")
    elif action == "classify":
        print("Classifying images...")
        sort_images_by_label()


def match_action(verb):
    for action, synonyms in SUPPORTED_ACTIONS.items():
        if verb.lower() in synonyms or verb.lower() == action:
            return action
    return None


def extract_targets(command):
    targets = []
    doc = nlp(command)
    for token in doc:
        if token.text.lower() in dynamic_label_map:
            targets.extend(dynamic_label_map[token.text.lower()])
    return targets


def process_command(command):
    
    print(f"Processing command: '{command}'")
    doc = nlp(command)

    action = None
    for token in doc:
        if token.pos_ == "VERB" and not action:
            action = match_action(token.text.lower())

    if action:
        targets = extract_targets(command)
        if action == "swap" and len(targets) < 2:
            print("Swap action requires two objects.")
        elif targets:
            perform_action(action, targets)
        else:
            perform_action(action, [])


def continuous_record_and_transcribe():
    print("Voice recognition started. Speak your commands.")
    while True:
        try:
            with sr.Microphone() as source:
                recognizer.adjust_for_ambient_noise(source, duration=1)
                print("Listening...")
                audio = recognizer.listen(source, timeout=7, phrase_time_limit=7)
                print("Processing...")
                try:
                    text = recognizer.recognize_google(audio)
                    print("You said:", text)
                    process_command(text)
                except sr.UnknownValueError:
                    print("Could not understand.")
                except sr.RequestError:
                    print("Network issue.")
        except KeyboardInterrupt:
            print("Voice recognition stopped.")
            break
        except Exception as e:
            print(f"Error: {e}")
        time.sleep(1)


def sort_images_by_label():
    animal_images = []
    other_images = []
    for idx, path in enumerate(image_paths):
        label = classify_image(path)
        # Use YOLO/TensorFlow prediction for label
        if any(animal in label.lower() for animal in animal_labels):
            animal_images.append({"id": idx + 1, "path": path, "label": label})
        else:
            other_images.append({"id": idx + 1, "path": path, "label": label})
    sorted_images = animal_images + other_images
    global grid
    grid = []
    for idx, img_data in enumerate(sorted_images):
        x = padding + (idx % cols) * (100 + padding)
        y = padding + (idx // cols) * (100 + padding)
        img = pygame.image.load(img_data["path"])
        grid.append({"id": img_data["id"], "image": pygame.transform.scale(img, (100, 100)), "pos": (x, y), "rotation": 0, "deleted": False})


def game_loop():
    global selected
    double_click_threshold = 300
    last_click_time = 0

    while True:
        screen.fill(WHITE)
        draw_images()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()

            if event.type == pygame.MOUSEBUTTONDOWN:
                mouse_pos = pygame.mouse.get_pos()
                clicked_image = get_clicked_image(mouse_pos)

                if event.button == 1:  # Left click
                    current_time = pygame.time.get_ticks()
                    if clicked_image:
                        if current_time - last_click_time < double_click_threshold:
                            clicked_image["deleted"] = True
                        else:
                            if selected is None:
                                selected = clicked_image
                            else:
                                selected["pos"], clicked_image["pos"] = clicked_image["pos"], selected["pos"]
                                selected = None
                        last_click_time = current_time

                elif event.button == 3 and clicked_image:  # Right click
                    clicked_image["rotation"] = (clicked_image["rotation"] + 90) % 360

                elif event.button == 2 and clicked_image:  # Middle click for prediction
                    label = classify_image(clicked_image["path"])
                    print(f"Prediction for image {clicked_image['id']}: {label}")

        pygame.display.update()

if __name__ == "__main__":
    voice_thread = threading.Thread(target=continuous_record_and_transcribe, daemon=True)
    voice_thread.start()

    game_loop()
