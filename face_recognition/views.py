from django.shortcuts import render, redirect, get_object_or_404
from django.views.generic import ListView, CreateView, DetailView, DeleteView, View
from django.urls import reverse_lazy
from django.http import JsonResponse
from django.contrib import messages
from django.views.decorators.csrf import csrf_exempt
from django.utils.decorators import method_decorator

import cv2
import numpy as np
import os
import base64
from PIL import Image
from io import BytesIO
import logging
import urllib.request
import tempfile

from .models import Person
from .forms import PersonForm, FaceRecognitionForm

# Setup logging
logger = logging.getLogger(__name__)

# Define cascade file paths and URL
CASCADE_FILENAME = 'haarcascade_frontalface_default.xml'
OPENCV_CASCADE_PATH = os.path.join(cv2.__path__[0], 'data', CASCADE_FILENAME)
PROJECT_DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
PROJECT_CASCADE_PATH = os.path.join(PROJECT_DATA_DIR, CASCADE_FILENAME)
CASCADE_URL = f'https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/{CASCADE_FILENAME}'

# Face detection and recognition initialization
face_cascade = None

def init_face_cascade():
    global face_cascade
    
    # Try to load from OpenCV's data directory
    if os.path.exists(OPENCV_CASCADE_PATH):
        logger.info(f"Loading cascade from OpenCV data: {OPENCV_CASCADE_PATH}")
        cascade = cv2.CascadeClassifier(OPENCV_CASCADE_PATH)
        if not cascade.empty():
            return cascade
        logger.warning("OpenCV cascade file exists but couldn't be loaded properly")
    
    # Try to load from project's data directory
    if not os.path.exists(PROJECT_DATA_DIR):
        try:
            os.makedirs(PROJECT_DATA_DIR, exist_ok=True)
            logger.info(f"Created data directory: {PROJECT_DATA_DIR}")
        except Exception as e:
            logger.error(f"Failed to create data directory: {str(e)}")
    
    # Check if we already have the file in our project data directory
    if os.path.exists(PROJECT_CASCADE_PATH):
        logger.info(f"Loading cascade from project data: {PROJECT_CASCADE_PATH}")
        cascade = cv2.CascadeClassifier(PROJECT_CASCADE_PATH)
        if not cascade.empty():
            return cascade
        logger.warning("Project cascade file exists but couldn't be loaded properly")
    
    # Download from GitHub if not found locally
    logger.info(f"Downloading cascade from GitHub: {CASCADE_URL}")
    try:
        with tempfile.NamedTemporaryFile(delete=False) as temp_file:
            temp_path = temp_file.name
            urllib.request.urlretrieve(CASCADE_URL, temp_path)
            
            # Verify the downloaded file works before saving it
            test_cascade = cv2.CascadeClassifier(temp_path)
            if test_cascade.empty():
                logger.error("Downloaded cascade file is invalid")
                os.unlink(temp_path)
                return None
                
            # Copy to project data directory
            try:
                with open(temp_path, 'rb') as src, open(PROJECT_CASCADE_PATH, 'wb') as dst:
                    dst.write(src.read())
                logger.info(f"Saved cascade file to: {PROJECT_CASCADE_PATH}")
                os.unlink(temp_path)
                return cv2.CascadeClassifier(PROJECT_CASCADE_PATH)
            except Exception as e:
                logger.error(f"Failed to save cascade file: {str(e)}")
                # If we can't save to project dir, use the temp file directly
                return test_cascade
    except Exception as e:
        logger.error(f"Failed to download cascade file: {str(e)}")
        return None

# Initialize the face cascade classifier
try:
    face_cascade = init_face_cascade()
    if face_cascade is None or face_cascade.empty():
        logger.error("Failed to initialize face cascade classifier")
        face_cascade = None
except Exception as e:
    logger.error(f"Error initializing face detection: {str(e)}")
    face_cascade = None

# Helper function to validate and preprocess image
def validate_image(image_path):
    """Validate and preprocess image for face detection"""
    try:
        # Load image using OpenCV
        image = cv2.imread(image_path)
        if image is None:
            return None, "Could not read image file"

        # Log image details for debugging
        h, w, c = image.shape if len(image.shape) == 3 else (*image.shape, 1)
        logger.debug(f"Image dimensions: {w}x{h}, channels: {c}")

        # Check if image is too small
        min_dimension = 60  # Increased minimum size for better detection
        if w < min_dimension or h < min_dimension:
            # Instead of returning error, resize small images to a workable size
            logger.warning(f"Image is very small: {w}x{h}, resizing to minimum dimensions")
            # Scale up small images to at least the minimum size
            scale = min_dimension / min(w, h)
            new_w, new_h = max(min_dimension, int(w * scale)), max(min_dimension, int(h * scale))
            image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
            w, h = new_w, new_h

        # Check if image is too large (resize if needed)
        max_dimension = 800  # Reduced from 1200 to avoid scaling issues
        if w > max_dimension or h > max_dimension:
            scale = max_dimension / max(w, h)
            new_w, new_h = int(w * scale), int(h * scale)
            logger.debug(f"Resizing large image from {w}x{h} to {new_w}x{new_h}")
            # Use INTER_AREA for downsampling for better quality
            image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)

        # Convert to grayscale for face detection
        try:
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                # Image is already grayscale
                gray = image
        except Exception as e:
            logger.error(f"Error converting image to grayscale: {str(e)}")
            return None, f"Error preprocessing image: {str(e)}"

        # Validate grayscale image
        if gray is None or gray.size == 0 or gray.dtype != np.uint8:
            logger.error("Invalid grayscale image: empty or wrong data type")
            return None, "Invalid grayscale image format"

        # Check if image has enough contrast
        min_val, max_val, _, _ = cv2.minMaxLoc(gray)
        if max_val - min_val < 30:  # Low contrast image
            logger.debug("Low contrast image detected, applying histogram equalization")
            # Apply histogram equalization to improve contrast
            gray = cv2.equalizeHist(gray)
        else:
            # For normal contrast images, use CLAHE for better results
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            gray = clahe.apply(gray)

        # Apply slight Gaussian blur to reduce noise
        gray = cv2.GaussianBlur(gray, (5, 5), 0)

        return gray, None
    except Exception as e:
        logger.error(f"Error validating image: {str(e)}")
        return None, f"Error validating image: {str(e)}"

# Helper functions for face recognition
def detect_faces(image_path):
    """Detect faces in an image and return face locations using OpenCV"""
    try:
        if face_cascade is None:
            return None, "Face detection not initialized properly"

        # Validate and preprocess image
        gray, error = validate_image(image_path)
        if error:
            return None, error

        # Get image dimensions for validation
        height, width = gray.shape
        logger.debug(f"Preprocessed grayscale image size: {width}x{height}")

        # Additional check for minimum size after preprocessing
        if width < 60 or height < 60:
            logger.warning("Image too small after preprocessing, adjusting size")
            gray = cv2.resize(gray, (max(60, width), max(60, height)), interpolation=cv2.INTER_CUBIC)
            height, width = gray.shape

        # If the image is very large, create a pyramid of scaled images to try
        scale_pyramid = [(1.0, gray)]
        if width > 400 or height > 400:
            # Create a pyramid of images at different scales
            for scale in [0.75, 0.5, 0.25]:
                scaled_width, scaled_height = int(width * scale), int(height * scale)
                if scaled_width > 60 and scaled_height > 60:  # Ensure scaled image is still large enough
                    scaled_img = cv2.resize(gray, (scaled_width, scaled_height), interpolation=cv2.INTER_AREA)
                    scale_pyramid.append((scale, scaled_img))

        # Updated detection parameters with more gradual scale factors
        detection_params = [
            # More gradual scale factors to avoid assertion errors
            {"scaleFactor": 1.05, "minNeighbors": 5, "minSize": (30, 30)},
            {"scaleFactor": 1.08, "minNeighbors": 4, "minSize": (25, 25)},
            {"scaleFactor": 1.1, "minNeighbors": 3, "minSize": (20, 20)},
            {"scaleFactor": 1.15, "minNeighbors": 2, "minSize": (15, 15)},
            {"scaleFactor": 1.2, "minNeighbors": 1, "minSize": (10, 10)}
        ]

        # Try detection on the pyramid of images with different parameters
        all_faces = []
        success = False

        for scale_factor, scaled_gray in scale_pyramid:
            for params in detection_params:
                try:
                    logger.debug(f"Attempting detection at scale {scale_factor} with params: {params}")
                    
                    # Add specific flag to handle scale issues
                    faces = face_cascade.detectMultiScale(
                        scaled_gray, 
                        scaleFactor=params["scaleFactor"], 
                        minNeighbors=params["minNeighbors"], 
                        minSize=params["minSize"],
                        flags=cv2.CASCADE_SCALE_IMAGE  # This flag can help with scale issues
                    )
                    
                    if len(faces) > 0:
                        logger.debug(f"Successfully detected {len(faces)} faces at scale {scale_factor}")
                        # Adjust face coordinates based on the scale
                        if scale_factor != 1.0:
                            # Convert numpy coordinates to Python integers and adjust for scale
                            faces = [(int(x / scale_factor), int(y / scale_factor), 
                                     int(w / scale_factor), int(h / scale_factor)) for (x, y, w, h) in faces]
                        else:
                            # Ensure all values are Python integers even when not rescaling
                            faces = [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in faces]
                        all_faces.extend(faces)
                        success = True
                        break
                
                except cv2.error as e:
                    error_str = str(e)
                    # Check for the specific assertion error
                    if "0 <= scaleIdx && scaleIdx < (int)scaleData->size()" in error_str:
                        logger.warning(f"Scale index error at scale {scale_factor}, trying different parameters")
                        continue
                    elif "(-215:Assertion failed)" in error_str:
                        logger.warning(f"OpenCV assertion error at scale {scale_factor}, trying different parameters")
                        continue
                    else:
                        logger.warning(f"OpenCV error at scale {scale_factor}: {error_str}")
                        continue
                
                except Exception as e:
                    logger.warning(f"Unexpected error at scale {scale_factor}: {str(e)}")
                    continue
            
            # If faces were found at this scale, we can break out of the scale pyramid loop
            if success:
                break

        # If no faces found using the cascade, try an alternative approach with LBP
        if len(all_faces) == 0:
            try:
                # Try LBP cascade as a fallback (if available)
                lbp_cascade_path = os.path.join(cv2.__path__[0], 'data', 'lbpcascade_frontalface.xml')
                if os.path.exists(lbp_cascade_path):
                    logger.debug("Attempting face detection with LBP cascade")
                    lbp_cascade = cv2.CascadeClassifier(lbp_cascade_path)
                    if not lbp_cascade.empty():
                        faces = lbp_cascade.detectMultiScale(
                            gray,
                            scaleFactor=1.1,
                            minNeighbors=3,
                            minSize=(20, 20),
                            flags=cv2.CASCADE_SCALE_IMAGE
                        )
                        if len(faces) > 0:
                            logger.debug(f"Successfully detected {len(faces)} faces with LBP cascade")
                            all_faces.extend(faces)
            except Exception as e:
                logger.warning(f"Error with LBP cascade fallback: {str(e)}")
        
        # Merge duplicate face detections and remove overlaps
        if len(all_faces) > 0:
            # Convert to numpy array for processing
            all_faces_array = np.array(all_faces)
            # Use non-maximum suppression to remove overlapping detections
            # Convert from (x, y, w, h) to (x, y, x+w, y+h)
            boxes = np.array([[x, y, x + w, y + h] for (x, y, w, h) in all_faces_array])
            
            # Simple approach to merge overlapping boxes
            merged_faces = []
            used = [False] * len(boxes)
            
            for i in range(len(boxes)):
                if used[i]:
                    continue
                    
                used[i] = True
                x1, y1, x2, y2 = boxes[i]
                
                for j in range(i + 1, len(boxes)):
                    if used[j]:
                        continue
                        
                    x1j, y1j, x2j, y2j = boxes[j]
                    
                    # Check if boxes overlap
                    if max(x1, x1j) < min(x2, x2j) and max(y1, y1j) < min(y2, y2j):
                        # Merge boxes
                        x1 = min(x1, x1j)
                        y1 = min(y1, y1j)
                        x2 = max(x2, x2j)
                        y2 = max(y2, y2j)
                        used[j] = True
                        
                # Convert to Python integers before appending
                merged_faces.append((int(x1), int(y1), int(x2 - x1), int(y2 - y1)))
                
            faces = np.array(merged_faces)
        else:
            faces = np.array([])
            
        # If still no faces detected
        if len(faces) == 0:
            return None, "No faces detected in the image"
        
        # Convert OpenCV face coordinates to a list of face locations
        face_locations = []
        for (x, y, w, h) in faces:
            # Convert numpy integers to Python integers
            x_int = int(x)
            y_int = int(y)
            w_int = int(w)
            h_int = int(h)
            
            # Add a validation check to ensure the face region is within image boundaries
            if x_int >= 0 and y_int >= 0 and w_int > 0 and h_int > 0:
                # Format as (top, right, bottom, left) with Python integers
                face_locations.append((
                    y_int,                  # top
                    x_int + w_int,          # right
                    y_int + h_int,          # bottom
                    x_int                   # left
                ))
            else:
                logger.warning(f"Invalid face coordinates detected: ({x_int}, {y_int}, {w_int}, {h_int})")
        
        # If we filtered out all face locations due to invalid coordinates
        if len(face_locations) == 0 and len(faces) > 0:
            logger.warning("All detected faces had invalid coordinates")
            return None, "Invalid face coordinates detected"
        
        # Return face locations
        return face_locations, None
    except cv2.error as e:
        # Handle specific OpenCV errors
        error_str = str(e)
        if "0 <= scaleIdx && scaleIdx < (int)scaleData->size()" in error_str:
            logger.error("OpenCV scale index error in face detection")
            # Create a fallback approach: try with a fixed, lower resolution image
            try:
                # Read the image again and resize to a fixed resolution
                img = cv2.imread(image_path)
                if img is not None:
                    # Resize to a safe resolution
                    fixed_img = cv2.resize(img, (320, 240), interpolation=cv2.INTER_AREA)
                    gray = cv2.cvtColor(fixed_img, cv2.COLOR_BGR2GRAY)
                    gray = cv2.equalizeHist(gray)
                    
                    # Try detection with very conservative parameters
                    faces = face_cascade.detectMultiScale(
                        gray,
                        scaleFactor=1.05,
                        minNeighbors=3,
                        minSize=(20, 20),
                        flags=cv2.CASCADE_SCALE_IMAGE
                    )
                    
                    if len(faces) > 0:
                        # Need to scale coordinates back to original image size
                        orig_img = cv2.imread(image_path)
                        h_ratio = orig_img.shape[0] / 240
                        w_ratio = orig_img.shape[1] / 320
                        
                        face_locations = []
                        for (x, y, w, h) in faces:
                            # Convert to Python integers and scale back to original dimensions
                            orig_x = int(x * w_ratio)
                            orig_y = int(y * h_ratio)
                            orig_w = int(w * w_ratio)
                            orig_h = int(h * h_ratio)
                            
                            # Ensure all values are Python integers, not numpy types
                            face_locations.append((
                                int(orig_y),                 # top
                                int(orig_x + orig_w),        # right
                                int(orig_y + orig_h),        # bottom
                                int(orig_x)                  # left
                            ))
                        
                        return face_locations, None
            except Exception as fallback_err:
                logger.error(f"Fallback method also failed: {str(fallback_err)}")
                
            return None, "Image scaling error during face detection"
        else:
            logger.error(f"OpenCV error in face detection: {error_str}")
            return None, f"OpenCV error: {error_str}"
    except Exception as e:
        logger.error(f"Error in face detection: {str(e)}")
        return None, str(e)

def extract_face(image_path, face_location):
    """Extract a face from an image based on location"""
    try:
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            return None
            
        # Extract face coordinates
        top, right, bottom, left = face_location
        
        # Extract the face
        face = image[top:bottom, left:right]
        
        return face
    except Exception as e:
        logger.error(f"Error extracting face: {str(e)}")
        return None

def recognize_face(uploaded_image_path):
    """Recognize faces in an uploaded image using OpenCV"""
    try:
        if face_cascade is None:
            return [], "Face detection not initialized properly"
        
        # Validate and preprocess image
        gray, error = validate_image(uploaded_image_path)
        if error:
            return [], error
            
        # Load the original image for visualization
        unknown_image = cv2.imread(uploaded_image_path)
        
        # Detect faces with robust error handling
        face_locations, error = detect_faces(uploaded_image_path)
        if error and error != "No faces detected in the image":
            logger.warning(f"Face detection error: {error}")
            return [], error
            
        if face_locations is None or len(face_locations) == 0:
            return [], "No valid faces detected in the uploaded image"
            
        # Log the detected faces
        logger.debug(f"Detected {len(face_locations)} faces")
        
        recognized_persons = []
        
        # Get all registered persons from the database
        persons = Person.objects.all()
        
        if not persons:
            return [], "No registered persons to compare with"
        
        # Process each detected face
        for face_idx, face_location in enumerate(face_locations):
            try:
                # Validate that we have a proper face_location tuple with 4 elements
                if len(face_location) != 4:
                    logger.warning(f"Invalid face location format: {face_location}")
                    continue
                    
                # Unpack the tuple safely (top, right, bottom, left)
                top, right, bottom, left = face_location
                
                # Convert any numpy integers to Python integers
                top = int(top)
                right = int(right)
                bottom = int(bottom)
                left = int(left)
                
                # Validate coordinates are numeric
                if not all(isinstance(coord, (int, float)) for coord in [top, right, bottom, left]):
                    logger.warning(f"Non-numeric values in face location after conversion: {face_location}")
                    continue
                
                # Convert to OpenCV format (x, y, w, h)
                x = left
                y = top
                w = right - left
                h = bottom - top
                
                # Validate that we have positive width and height
                if w <= 0 or h <= 0:
                    logger.warning(f"Invalid face dimensions: w={w}, h={h} from location {face_location}")
                    continue
                
                # Validate image boundaries
                height, width = gray.shape
                if x < 0 or y < 0 or x + w > width or y + h > height:
                    # Adjust coordinates to fit within image boundaries
                    original_coords = (x, y, w, h)
                    x = max(0, x)
                    y = max(0, y)
                    w = min(width - x, w)
                    h = min(height - y, h)
                    logger.warning(f"Adjusted face coordinates from {original_coords} to ({x}, {y}, {w}, {h})")
                
                # Skip if adjusted dimensions are too small
                if w < 10 or h < 10:
                    logger.warning(f"Face region too small after adjustment: {w}x{h}")
                    continue
                
                # Extract the face region - within the same try block to maintain scope
                try:
                    # Store coordinates in local variables to ensure proper scope
                    face_x, face_y, face_w, face_h = x, y, w, h
                    
                    # Extract face ROI
                    face_roi = gray[face_y:face_y+face_h, face_x:face_x+face_w]
                    
                    # Check if face region is valid
                    if face_roi is None or face_roi.size == 0:
                        logger.warning(f"Invalid face region extracted for face #{face_idx}")
                        continue
                    
                    # Resize for consistency
                    face_roi = cv2.resize(face_roi, (100, 100))
                except cv2.error as resize_err:
                    logger.error(f"OpenCV error resizing face region: {str(resize_err)}")
                    continue
                except Exception as extract_err:
                    logger.error(f"Error extracting face region: {str(extract_err)}")
                    continue
                
                # Create a local copy of face_roi to ensure it stays in scope
                # for the person comparison loop
                current_face_roi = face_roi.copy()
                
                # Compare with registered faces using simple template matching
                best_match = None
                highest_confidence = 0
                
                for person in persons:
                    try:
                        # Ensure we have a valid face_roi to compare with
                        if current_face_roi is None or current_face_roi.size == 0:
                            logger.warning(f"Invalid face_roi when comparing with {person.name}")
                            continue
                            
                        # Load person's photo
                        person_img = cv2.imread(person.photo.path)
                        if person_img is None:
                            logger.warning(f"Could not load image for {person.name}")
                            continue
                        
                        # Convert to grayscale
                        person_gray = cv2.cvtColor(person_img, cv2.COLOR_BGR2GRAY)
                        
                        # Detect face in the person's photo with robust parameters
                        person_face_locations, person_error = detect_faces(person.photo.path)
                        if person_error and person_error != "No faces detected in the image":
                            logger.warning(f"Error detecting face in {person.name}'s photo: {person_error}")
                            continue
                            
                        if not person_face_locations or len(person_face_locations) == 0:
                            logger.warning(f"No faces found in {person.name}'s photo")
                            continue
                        
                        # Process the first detected face from reference photo
                        person_face_location = person_face_locations[0]  # Get the first face
                        
                        # Unpack face location tuple (top, right, bottom, left)
                        try:
                            p_top, p_right, p_bottom, p_left = person_face_location
                            
                            # Convert any numpy integers to Python integers
                            p_top = int(p_top)
                            p_right = int(p_right)
                            p_bottom = int(p_bottom)
                            p_left = int(p_left)
                            
                            # Convert to OpenCV format (x, y, w, h)
                            person_x = p_left
                            person_y = p_top
                            person_w = p_right - p_left
                            person_h = p_bottom - p_top
                            
                            # Validate dimensions
                            if person_w <= 0 or person_h <= 0:
                                logger.warning(f"Invalid dimensions for {person.name}'s face")
                                continue
                                
                            # Extract person's face
                            person_face = person_gray[person_y:person_y+person_h, person_x:person_x+person_w]
                            
                            # Check if face is valid
                            if person_face is None or person_face.size == 0:
                                logger.warning(f"Invalid face region for {person.name}")
                                continue
                                
                            # Resize to same dimensions
                            person_face = cv2.resize(person_face, (100, 100))
                            
                            # Create a local copy to ensure proper scope
                            person_face_copy = person_face.copy()
                            
                            # Template matching for similarity
                            result = cv2.matchTemplate(current_face_roi, person_face_copy, cv2.TM_CCOEFF_NORMED)
                            similarity = float(result[0][0])
                            
                            # Normalize similarity to confidence level (0-1)
                            confidence = max(0, similarity)
                            
                            # Update best match if confidence is high enough
                            if confidence > 0.5 and confidence > highest_confidence:
                                highest_confidence = confidence
                                best_match = person
                                logger.debug(f"New best match: {person.name} with confidence {confidence:.2f}")
                        except Exception as face_error:
                            logger.error(f"Error processing {person.name}'s face: {str(face_error)}")
                            continue
                    except cv2.error as cv_err:
                        logger.error(f"OpenCV error with {person.name}'s face: {str(cv_err)}")
                        continue
                    except Exception as e:
                        logger.error(f"Error comparing with person {person.name}: {str(e)}")
                        continue
                
                # Add recognized person to results
                if best_match:
                    recognized_persons.append({
                        'name': best_match.name,
                        'id': best_match.id,
                        'confidence': highest_confidence,
                    })
            except Exception as outer_e:
                logger.error(f"Error processing face #{face_idx}: {str(outer_e)}")
                continue
        
        return recognized_persons, None
    except Exception as e:
        logger.error(f"Error in face recognition: {str(e)}")
        return [], str(e)


# Views
class HomeView(View):
    """Home page view with upload form and webcam interface"""
    def get(self, request):
        form = FaceRecognitionForm()
        return render(request, 'face_recognition/index.html', {'form': form})


class PersonListView(ListView):
    """View to list all registered persons"""
    model = Person
    template_name = 'face_recognition/person_list.html'
    context_object_name = 'persons'


class PersonCreateView(CreateView):
    """View to create a new person with face detection"""
    model = Person
    form_class = PersonForm
    template_name = 'face_recognition/person_form.html'
    success_url = reverse_lazy('person_list')
    
    def form_valid(self, form):
        # First check if face detection is available
        if face_cascade is None:
            messages.error(self.request, "Face detection is not available. Please ensure OpenCV is properly installed.")
            return self.form_invalid(form)
            
        # Save the form to get the instance with the uploaded image
        self.object = form.save()
        
        try:
            # Check if face is detected in the uploaded image
            face_locations, error = detect_faces(self.object.photo.path)
            
            if error and "No faces detected" not in error:
                # Only delete for technical errors, not for "No faces detected"
                self.object.delete()
                messages.error(self.request, f"Error: {error}")
                return self.form_invalid(form)
            
            if error and "No faces detected" in error:
                # Special handling for no faces
                self.object.delete()
                messages.error(self.request, "No faces were detected in the uploaded image. Please upload a clear photo with a face.")
                return self.form_invalid(form)
            
            if not face_locations:
                # Delete the object if no face was detected
                self.object.delete()
                messages.error(self.request, "No face detected in the uploaded image")
                return self.form_invalid(form)
            
            messages.success(self.request, f"{self.object.name} has been registered successfully")
            return redirect(self.success_url)
        except Exception as e:
            # Handle any unexpected errors
            logger.error(f"Error in form validation: {str(e)}")
            self.object.delete()
            messages.error(self.request, f"An unexpected error occurred: {str(e)}")
            return self.form_invalid(form)


class PersonDeleteView(DeleteView):
    """View to delete a person"""
    model = Person
    success_url = reverse_lazy('person_list')
    template_name = 'face_recognition/person_confirm_delete.html'


@method_decorator(csrf_exempt, name='dispatch')
class FaceRecognitionView(View):
    """API view for face recognition"""
    def post(self, request):
        # First check if face detection is available
        if face_cascade is None:
            return JsonResponse({'success': False, 'error': 'Face detection is not available. Please ensure OpenCV is properly installed.'})
        
        # Process form data (file upload)
        form = FaceRecognitionForm(request.POST, request.FILES)
        
        if form.is_valid():
            try:
                uploaded_image = form.cleaned_data['photo']
                
                # Create a temporary file to store the uploaded image
                import tempfile
                with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as temp_file:
                    temp_path = temp_file.name
                    
                    # Save the uploaded image to the temporary file
                    for chunk in uploaded_image.chunks():
                        temp_file.write(chunk)
                
                # Process the uploaded image
                recognized_persons, error = recognize_face(temp_path)
                
                # Clean up the temporary file
                try:
                    os.unlink(temp_path)
                except Exception as e:
                    logger.warning(f"Error deleting temporary file: {str(e)}")
                
                if error:
                    return JsonResponse({'success': False, 'error': error})
                
                # Return the recognition results
                return JsonResponse({
                    'success': True,
                    'recognized_persons': recognized_persons
                })
                
            except Exception as e:
                logger.error(f"Error in face recognition API: {str(e)}")
                return JsonResponse({'success': False, 'error': f'Server error: {str(e)}'})
        
        # Handle webcam image (base64 encoded image from canvas)
        elif request.POST.get('image_data'):
            try:
                # Get base64 image data from request
                image_data = request.POST.get('image_data')
                if image_data:
                    # Remove the data URL header if present
                    if image_data.startswith('data:image'):
                        image_data = image_data.split(',')[1]
                    
                    # Decode base64 image
                    image_bytes = base64.b64decode(image_data)
                    
                    # Create a temporary file to store the image
                    import tempfile
                    with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as temp_file:
                        temp_path = temp_file.name
                        temp_file.write(image_bytes)
                    
                    # Process the image
                    recognized_persons, error = recognize_face(temp_path)
                    
                    # Clean up the temporary file
                    try:
                        os.unlink(temp_path)
                    except Exception as e:
                        logger.warning(f"Error deleting temporary file: {str(e)}")
                    
                    if error:
                        return JsonResponse({'success': False, 'error': error})
                    
                    # Return the recognition results
                    return JsonResponse({
                        'success': True,
                        'recognized_persons': recognized_persons
                    })
                
                else:
                    return JsonResponse({'success': False, 'error': 'No image data received'})
                    
            except Exception as e:
                logger.error(f"Error processing webcam image: {str(e)}")
                return JsonResponse({'success': False, 'error': f'Server error: {str(e)}'})
        
        return JsonResponse({'success': False, 'error': 'Invalid request. Please upload an image file or provide image data.'})

    def get(self, request):
        return JsonResponse({'success': False, 'error': 'Method not allowed. Use POST to submit images for recognition.'})
