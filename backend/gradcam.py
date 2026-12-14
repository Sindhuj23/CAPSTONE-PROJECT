
import torch
import torch.nn.functional as F


class EfficientNetGradCAM:
    """Grad-CAM for EfficientNetB0 (hooks last feature block)."""

    def __init__(self, model):
        self.model = model
        self.activations = None
        self.gradients = None
        # model.encoder[0] is network.features; [-1] is the last MBConv block
        self.target_layer = model.encoder[0][-1]
        self.target_layer.register_forward_hook(self._save_activations)
        self.target_layer.register_full_backward_hook(self._save_gradients)

    def _save_activations(self, module, inputs, output):
        self.activations = output

    def _save_gradients(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def generate(self, input_tensor, target_class):
        self.model.zero_grad(set_to_none=True)
        self.activations = None
        self.gradients = None

        with torch.enable_grad():
            logits = self.model(input_tensor)
            score = logits[:, target_class].sum()
            score.backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Could not capture EfficientNet gradients.")

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))

        cam_min = cam.amin(dim=(2, 3), keepdim=True)
        cam_max = cam.amax(dim=(2, 3), keepdim=True)
        cam = (cam - cam_min) / (cam_max - cam_min + 1e-8)

        cam = F.interpolate(
            cam,
            size=(input_tensor.shape[2], input_tensor.shape[3]),
            mode="bilinear",
            align_corners=False,
        )

        return cam.squeeze().detach().cpu()


class ViTGradCAM:
    def __init__(self, model):
        self.model = model
        self.activations = None
        self.gradients = None

        # The classifier reads only the CLS token, so patch gradients are zero
        # at the last layer's output. Hook the input of its attention instead.
        self.target_layer = model.model.vit.encoder.layer[-1].layernorm_before
        self.target_layer.register_forward_hook(self.save_activations)

    def save_activations(self, module, inputs, output):
        self.activations = output

        if self.activations.requires_grad:
            self.activations.register_hook(self.save_gradients)

    def save_gradients(self, gradients):
        self.gradients = gradients

    def generate(self, input_tensor, target_class):
        self.model.zero_grad(set_to_none=True)
        self.activations = None
        self.gradients = None

        with torch.enable_grad():
            logits = self.model(input_tensor)
            score = logits[:, target_class].sum()
            score.backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Could not capture ViT gradients.")

        activations = self.activations[:, 1:, :]
        gradients = self.gradients[:, 1:, :]

        weights = gradients.mean(dim=1, keepdim=True)
        cam = F.relu((weights * activations).sum(dim=-1))

        cam = cam.reshape(input_tensor.shape[0], 1, 14, 14)

        cam_min = cam.amin(dim=(2, 3), keepdim=True)
        cam_max = cam.amax(dim=(2, 3), keepdim=True)
        cam = (cam - cam_min) / (cam_max - cam_min + 1e-8)

        cam = F.interpolate(
            cam,
            size=(224, 224),
            mode="bilinear",
            align_corners=False
        )

        return cam.squeeze().detach().cpu()
