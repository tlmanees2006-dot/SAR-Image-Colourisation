import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.utils import save_image
from PIL import Image
import os

# Define the diffusion model architecture - FIXED INIT METHOD
class DiffusionModel(nn.Module):
    def __init__(self):  # CORRECTED: __init__ instead of init
        super(DiffusionModel, self).__init__()  # CORRECTED: __init__ instead of init
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
        )
        self.bottleneck = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 3, kernel_size=3, stride=1, padding=1),
            nn.Tanh(),
        )

    def forward(self, x):
        encoded = self.encoder(x)
        bottleneck = self.bottleneck(encoded)
        decoded = self.decoder(bottleneck)
        return decoded

# Load the trained model
model = DiffusionModel()

# Check if the model file exists first
model_path = r"/sar_colorization_model1.pth"
if not os.path.exists(model_path):
    raise FileNotFoundError(f"Model file not found at: {model_path}")

# Load with map_location to handle device compatibility
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()  # Set the model to evaluation mode

# Set device (use CPU if CUDA is not available)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
model.to(device)

# Function to load a single grayscale image for testing
def load_single_grayscale_image(image_path):
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image file not found at: {image_path}")
    
    transform = transforms.Compose([transforms.ToTensor()])
    image = transform(Image.open(image_path).convert('L')).unsqueeze(0)  # Convert to 4D tensor (batch size 1)
    return image

# Path to the single grayscale image
test_image_path = r"/sar.jpg"

# Check if test image exists
if not os.path.exists(test_image_path):
    raise FileNotFoundError(f"Test image not found at: {test_image_path}")

# Load the test image
test_image = load_single_grayscale_image(test_image_path)

# Run inference and save the colorized image
output_dir = r"/content/drive/MyDrive/CIFAR-10"
os.makedirs(output_dir, exist_ok=True)

with torch.no_grad():
    test_image = test_image.to(device)
    output = model(test_image)
    output = output.squeeze(0)  # Remove batch dimension
    output_image_path = os.path.join(output_dir, os.path.basename(test_image_path).replace('.jpg', '_colorized.jpg'))
    save_image(output, output_image_path)
    print(f"Colorized image saved to {output_image_path}")

print("Inference completed and colorized image saved.")
