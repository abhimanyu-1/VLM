from flask import Flask, request, jsonify
from flask_cors import CORS
from transformers import AutoProcessor, AutoModelForImageTextToText
import torch
import os
import logging
from werkzeug.utils import secure_filename
import cv2
import numpy as np
from PIL import Image

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)  # Enable CORS for frontend integration

# Configuration
UPLOAD_FOLDER = 'uploads'
TEMP_FOLDER = 'temp_frames'
ALLOWED_VIDEO_EXTENSIONS = {'mp4', 'avi', 'mov', 'wmv', 'mkv', 'flv', 'webm'}
MAX_CONTENT_LENGTH = 100 * 1024 * 1024  # 100MB max file size

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['TEMP_FOLDER'] = TEMP_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_CONTENT_LENGTH

# Create directories if they don't exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(TEMP_FOLDER, exist_ok=True)

# Global variables for model and processor
model = None
processor = None

def load_model():
    """Load the SmolVLM2 model and processor"""
    global model, processor
    try:
        logger.info("Loading SmolVLM2 model...")
        model_path = "HuggingFaceTB/SmolVLM2-256M-Video-Instruct"
        
        processor = AutoProcessor.from_pretrained(model_path)
        model = AutoModelForImageTextToText.from_pretrained(model_path).to("cpu")
        
        logger.info("Model loaded successfully!")
        return True
    except Exception as e:
        logger.error(f"Failed to load model: {str(e)}")
        return False

def allowed_video_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_VIDEO_EXTENSIONS

def extract_video_frames(video_path, num_frames=8, max_duration=30):
    """Extract frames from video for processing"""
    try:
        # Open video file
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError("Could not open video file")
        
        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps if fps > 0 else 0
        
        logger.info(f"Video info: Duration={duration:.2f}s, FPS={fps}, Total frames={total_frames}")
        
        # Limit video duration for processing
        if duration > max_duration:
            total_frames = int(max_duration * fps)
            logger.info(f"Video too long, processing first {max_duration} seconds")
        
        # Calculate frame intervals
        if total_frames <= num_frames:
            frame_indices = list(range(total_frames))
        else:
            frame_indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
        
        frames = []
        frame_paths = []
        
        for i, frame_idx in enumerate(frame_indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            
            if ret:
                # Convert BGR to RGB
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame_rgb = cv2.resize(frame_rgb, (512, 512))
                frames.append(frame_rgb)
                
                # Save frame temporarily
                frame_path = os.path.join(app.config['TEMP_FOLDER'], f'frame_{i}.jpg')
                cv2.imwrite(frame_path, frame)
                frame_paths.append(frame_path)
        
        cap.release()
        
        video_info = {
            'duration': duration,
            'fps': fps,
            'total_frames': total_frames,
            'extracted_frames': len(frames)
        }
        
        return frames, frame_paths, video_info
        
    except Exception as e:
        logger.error(f"Error extracting frames: {str(e)}")
        raise e

def describe_video(video_path, prompt="Describe this video in detail"):
    """Generate description for a video using SmolVLM2"""
    try:
        logger.info(f"Processing video: {video_path}")
        
        # Extract frames from video
        frames, frame_paths, video_info = extract_video_frames(video_path)
        
        if not frames:
            raise ValueError("No frames could be extracted from the video")
        
        # Use the first few frames or middle frame for description
        # For SmolVLM2, we'll process the video as if it were a single representative frame
        # In a more advanced setup, you could process multiple frames
        representative_frame_path = frame_paths[len(frame_paths) // 2]  # Use middle frame
        representative_frame = Image.open(representative_frame_path).convert("RGB")
        # Prepare messages for the model (treating video as image for now)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "path": representative_frame},
                    {"type": "text", "text": f"This is a frame from a video. {prompt}. Please describe what you can see and infer about the video content."}
                ]
            },
        ]
        
        # Process the input
        inputs = processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(model.device)
        
        # Generate description
        with torch.no_grad():
            generated_ids = model.generate(
                **inputs, 
                do_sample=False, 
                max_new_tokens=256,  # More tokens for video descriptions
                pad_token_id=processor.tokenizer.eos_token_id
            )
        new_tokens = generated_ids[:, inputs["input_ids"].shape[1]:]

        # Decode the generated text
        generated_texts = processor.batch_decode(
            new_tokens,
            skip_special_tokens=True,
        )
        
        # Extract only the generated part (remove the input prompt)
        full_text = generated_texts[0]
        if "assistant\n" in full_text:
            description = full_text.split("assistant\n")[-1].strip()
        else:
            description = full_text.strip()
        
        # Clean up temporary frame files
        for frame_path in frame_paths:
            if os.path.exists(frame_path):
                os.remove(frame_path)
    
        return description, video_info
        
    except Exception as e:
        logger.error(f"Error generating video description: {str(e)}")
        # Clean up on error
        try:
            for frame_path in frame_paths if 'frame_paths' in locals() else []:
                if os.path.exists(frame_path):
                    os.remove(frame_path)
        except:
            pass
        raise e

def get_video_info(video_path):
    """Get basic video information"""
    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return None
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = frame_count / fps if fps > 0 else 0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        cap.release()
        
        return {
            'duration': duration,
            'fps': fps,
            'frame_count': frame_count,
            'resolution': f"{width}x{height}",
            'width': width,
            'height': height
        }
    except Exception as e:
        logger.error(f"Error getting video info: {str(e)}")
        return None

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        "status": "healthy",
        "model_loaded": model is not None and processor is not None,
        "opencv_available": True,
        "temp_folder": app.config['TEMP_FOLDER']
    })

@app.route('/api/describe-video', methods=['POST'])
def describe_video_endpoint():
    """Main endpoint for video description"""
    try:
        # Check if model is loaded
        if model is None or processor is None:
            return jsonify({
                "error": "Model not loaded. Please wait for model initialization."
            }), 503
            
        # Check if file is in request
        if 'video' not in request.files:
            return jsonify({"error": "No video file provided"}), 400
        
        file = request.files['video']
        
        # Check if file is selected
        if file.filename == '':
            return jsonify({"error": "No file selected"}), 400
        
        # Check file type
        if not allowed_video_file(file.filename):
            return jsonify({
                "error": f"File type not allowed. Supported types: {', '.join(ALLOWED_VIDEO_EXTENSIONS)}"
            }), 400
        
        # Get custom prompt if provided
        custom_prompt = request.form.get('prompt', 'Describe this video in detail')
        
        # Save uploaded file temporarily
        filename = secure_filename(file.filename)
        temp_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(temp_path)
        
        try:
            # Get video info
            video_info = get_video_info(temp_path)
            file_size = os.path.getsize(temp_path)
            
            if video_info is None:
                return jsonify({
                    "error": "Invalid video file or corrupted video",
                    "status": "error"
                }), 400
            
            # Generate description
            logger.info(f"Starting video description for: {filename}")
            description, processing_info = describe_video(temp_path, custom_prompt)
            
            response_data = {
                "description": description,
                "video_info": {
                    "filename": filename,
                    "size_bytes": file_size,
                    "size_mb": round(file_size / (1024 * 1024), 2),
                    "duration": round(video_info['duration'], 2),
                    "fps": video_info['fps'],
                    "resolution": video_info['resolution'],
                    "frames_processed": processing_info.get('extracted_frames', 0)
                },
                "prompt_used": custom_prompt,
                "status": "success"
            }
            
            return jsonify(response_data)
            
        finally:
            # Clean up temporary file
            if os.path.exists(temp_path):
                os.remove(temp_path)
                
    except Exception as e:
        logger.error(f"Error in describe_video_endpoint: {str(e)}")
        return jsonify({
            "error": f"Failed to process video: {str(e)}",
            "status": "error"
        }), 500

@app.route('/api/model-info', methods=['GET'])
def model_info():
    """Get information about the loaded model"""
    return jsonify({
        "model_name": "HuggingFaceTB/SmolVLM2-256M-Video-Instruct",
        "model_loaded": model is not None,
        "processor_loaded": processor is not None,
        "device": "cpu",
        "supported_video_formats": list(ALLOWED_VIDEO_EXTENSIONS),
        "max_file_size_mb": MAX_CONTENT_LENGTH / (1024 * 1024),
        "opencv_version": cv2.__version__,
        "processing_method": "frame_extraction"
    })

@app.route('/api/video-info', methods=['POST'])
def get_video_info_endpoint():
    """Get video information without processing"""
    try:
        if 'video' not in request.files:
            return jsonify({"error": "No video file provided"}), 400
        
        file = request.files['video']
        if file.filename == '':
            return jsonify({"error": "No file selected"}), 400
        
        if not allowed_video_file(file.filename):
            return jsonify({"error": "Invalid video file type"}), 400
        
        # Save temporarily to analyze
        filename = secure_filename(file.filename)
        temp_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(temp_path)
        
        try:
            video_info = get_video_info(temp_path)
            file_size = os.path.getsize(temp_path)
            
            if video_info is None:
                return jsonify({"error": "Could not analyze video file"}), 400
            
            return jsonify({
                "filename": filename,
                "size_mb": round(file_size / (1024 * 1024), 2),
                "duration": round(video_info['duration'], 2),
                "fps": video_info['fps'],
                "resolution": video_info['resolution'],
                "frame_count": video_info['frame_count'],
                "status": "success"
            })
            
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)
                
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.errorhandler(413)
def too_large(e):
    return jsonify({
        "error": f"File too large. Maximum size is {MAX_CONTENT_LENGTH / (1024 * 1024):.0f}MB"
    }), 413

@app.errorhandler(404)
def not_found(e):
    return jsonify({"error": "Endpoint not found"}), 404

@app.errorhandler(500)
def internal_error(e):
    return jsonify({"error": "Internal server error"}), 500

if __name__ == '__main__':
    print("Starting Flask Video Description Server...")
    print("Loading SmolVLM2 model (this may take a few minutes)...")
    
    # Load model on startup
    if load_model():
        print("✅ Model loaded successfully!")
        print("🚀 Server starting on http://localhost:5000")
        print("\nAvailable endpoints:")
        print("  POST /api/describe-video - Upload video file for description")
        print("  POST /api/video-info - Get video information without processing")
        print("  GET /health - Health check")
        print("  GET /api/model-info - Model information")
        print("\nSupported video formats:", ", ".join(ALLOWED_VIDEO_EXTENSIONS))
        
        app.run(debug=True, host='0.0.0.0', port=5000)
    else:
        print("❌ Failed to load model. Please check your setup.")