from torchvision.transforms import v2
import torch

def get_transforms(config, is_train=True):
    img_size = config['data']["image_size"]
    rot_limit = config['augmentation']['rotate_limit']
    apply_aug = config['augmentation']['apply']

    resize = v2.Resize((img_size, img_size))
    to_float = [
        v2.ToImage(), # Modern way to handle tensors
        v2.ToDtype(torch.float32, scale=True)
    ]

    if apply_aug and is_train:
        # resize first so flip and rotation work on the small image, which is much faster
        spatial_aug = [
            v2.RandomHorizontalFlip(p=0.5),
            # bilinear is for the image, masks are always rotated with nearest
            v2.RandomRotation(degrees=rot_limit, interpolation=v2.InterpolationMode.BILINEAR)
        ]

        train_transforms = v2.Compose([resize] + spatial_aug + to_float)
    else:
        train_transforms = v2.Compose([resize] + to_float)

    # Normalization (applies only to the image)
    normalize = v2.Normalize(
        mean=[0.485, 0.456, 0.406], 
        std=[0.229, 0.224, 0.225]
    )

    return train_transforms, normalize

