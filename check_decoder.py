
import torch
from PIL import Image
from torchvision import transforms
from torchvision.utils import save_image
from utils.model import VGGEncoder, Decoder
from utils.utils import adaptive_instance_normalization

device = torch.device("cpu")

encoder = VGGEncoder("vgg_normalised.pth").to(device)
encoder.eval()

transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(128),
    transforms.ToTensor()
])

content = transform(
    Image.open("content_data/avril.jpg").convert("RGB")
).unsqueeze(0)

style = transform(
    Image.open("style_data/brushstrokes.jpg").convert("RGB")
).unsqueeze(0)

with torch.no_grad():
    c_feats = encoder(content)
    s_feats = encoder(style)
    target = adaptive_instance_normalization(c_feats[-1], s_feats[-1])

    for epoch in [5, 10, 15, 20]:
        decoder = Decoder().to(device)

        path = f"experiment/cpu_training_20/decoder_{epoch}.pth"
        decoder.load_state_dict(
            torch.load(path, map_location=device, weights_only=True)
        )
        decoder.eval()

        generated = decoder(target).clamp(0, 1)

        output = torch.cat([content, style, generated], dim=0)

        save_image(
            output,
            f"comparison_epoch_{epoch}.png",
            nrow=1
        )

        print(f"Epoch {epoch}: comparison saved")
