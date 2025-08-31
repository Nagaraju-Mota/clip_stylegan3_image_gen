import os, math, random
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from torch import nn
from PIL import Image
import clip
import dnnlib
import legacy

# =========================
# Config
# =========================
device   = "cuda" if torch.cuda.is_available() else "cpu"
outdir   = "./out_latent_fusion_auto"
os.makedirs(outdir, exist_ok=True)

prompt = "a dog in the ocean at sunset"

# Domain -> pretrained StyleGAN3 path
domain_models: Dict[str, str] = {
    "faces":      "./stylegan3-t-ffhq-1024x1024.pkl",
    "animals":    "./stylegan3-t-afhqv2-512x512.pkl",
    "paintings":  "./stylegan3-t-metfaces-1024x1024.pkl",
}

# Domain -> CLIP probing text (used to pick relevant domains + weights)
domain_probe_text: Dict[str, str] = {
    "faces":     "a human face portrait photo",
    "animals":   "an animal or pet photo",
    "paintings": "a fine art portrait painting",
    "landscapes":"a wide outdoor landscape photo",
    "churches":  "a church interior photo with architecture",
    "bedrooms":  "an indoor bedroom photo background",
}

# Stage / optimization hyperparameters
steps_s1       = 300    # per-domain latent search
steps_s2       = 150    # fusion fine-tune
lr_s1          = 0.07
lr_s2          = 0.03
cutn_s1        = 48
cutn_s2        = 64
cut_pow        = 1.0
seed           = 42

# Regularization (stay near w_avg, reduce drifting)
lambda_w_avg   = 0.05

# Domain selection
domain_min_sim = 0.15   # drop domains below this CLIP similarity to the prompt
sim_temperature= 0.5    # softmax temperature for fusion weights (smaller = peakier)

# Save cadence
save_every_s1  = 50
save_every_s2  = 25

if seed is not None:
    torch.manual_seed(seed)
    random.seed(seed)

# =========================
# CLIP setup
# =========================
print("Loading CLIP...")
clip_model, _ = clip.load("ViT-B/32", device=device)
clip_model.eval()

CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device).view(1,3,1,1)
CLIP_STD  = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device).view(1,3,1,1)

@torch.no_grad()
def encode_text(text: str) -> torch.Tensor:
    tok = clip.tokenize([text], truncate=True).to(device)
    feat = clip_model.encode_text(tok).float()
    return feat / feat.norm(dim=-1, keepdim=True)

def cosine_lr(step, max_steps, lr_max, lr_min):
    if max_steps <= 1: return lr_min
    t = step / (max_steps - 1)
    return lr_min + 0.5 * (lr_max - lr_min) * (1 + math.cos(math.pi * t))

class MakeCutouts(nn.Module):
    def __init__(self, cut_size=224, cutn=32, cut_pow=1.0):
        super().__init__()
        self.cut_size = cut_size
        self.cutn     = cutn
        self.cut_pow  = cut_pow

    def forward(self, img):  # [B,3,H,W] in [0,1]
        b, c, h, w = img.shape
        outs = []
        for _ in range(self.cutn):
            size = int((torch.rand(1, device=img.device)**self.cut_pow)
                       * (min(h, w) - self.cut_size) + self.cut_size)
            top  = torch.randint(0, h - size + 1, (1,), device=img.device).item()
            left = torch.randint(0, w - size + 1, (1,), device=img.device).item()
            cut  = img[:, :, top:top+size, left:left+size]
            cut  = F.interpolate(cut, size=(224, 224), mode="bilinear", align_corners=False)
            if torch.rand(1, device=img.device) < 0.5:
                cut = torch.flip(cut, dims=[3])
            outs.append(cut)
        return torch.cat(outs, dim=0)

def clip_image_feats(img_bchw: torch.Tensor, cut_maker: MakeCutouts) -> torch.Tensor:
    # img in [0,1]
    cuts = cut_maker(img_bchw)
    cuts = (cuts - CLIP_MEAN) / CLIP_STD
    feats = clip_model.encode_image(cuts).float()
    return feats / feats.norm(dim=-1, keepdim=True)  # [cutn, 512]

def synth(G, w, noise_mode="const"):
    img = G.synthesis(w, noise_mode=noise_mode)   # [-1,1]
    img = (img.clamp(-1,1) + 1) / 2.0             # [0,1]
    return img

def save_img(img_bchw: torch.Tensor, path: str):
    with torch.no_grad():
        x = (img_bchw[0].detach().clamp(0,1) * 255).to(torch.uint8).permute(1,2,0).cpu().numpy()
        Image.fromarray(x, "RGB").save(path)

def resample_ws(w: torch.Tensor, target_num_ws: int) -> torch.Tensor:
    """Resample ws (num_layers) to match a target num_ws via 1D linear interpolation."""
    n_src = w.shape[1]
    if n_src == target_num_ws:
        return w
    w_chl = w.permute(0, 2, 1)  # [1, w_dim, num_ws_src]
    w_res = F.interpolate(w_chl, size=target_num_ws, mode="linear", align_corners=True)
    return w_res.permute(0, 2, 1)

# =========================
# Encode prompt & domains
# =========================
text_feat = encode_text(prompt)

# Pre-encode domain probes
domain_scores = {}
for dom, probe in domain_probe_text.items():
    if dom not in domain_models:
        continue
    dom_feat = encode_text(probe)
    # cosine similarity between prompt and domain description
    score = (text_feat @ dom_feat.T).item()
    domain_scores[dom] = score

# Filter by availability + similarity
selected_domains = []
for dom, pkl in domain_models.items():
    if dom not in domain_scores:
        continue
    if not os.path.isfile(pkl) or os.path.getsize(pkl) < 1e6:  # ~1MB guard to skip .html/redirect files
        print(f"[WARN] Missing/incomplete model for domain '{dom}': {pkl} (skipping).")
        continue
    if domain_scores[dom] < domain_min_sim:
        continue
    selected_domains.append(dom)

if not selected_domains:
    # Fallback: choose the single best domain that exists
    existing = [(dom, s) for dom, s in domain_scores.items()
                if os.path.isfile(domain_models.get(dom, "")) and os.path.getsize(domain_models[dom]) > 1e6]
    if not existing:
        raise FileNotFoundError("No valid StyleGAN3 PKLs found. Please provide at least one trained model.")
    best_dom = max(existing, key=lambda x: x[1])[0]
    selected_domains = [best_dom]

print("Prompt:", prompt)
print("Domain CLIP scores:", {d: round(domain_scores[d], 3) for d in selected_domains})
print("Selected domains:", selected_domains)

# =========================
# Load chosen generators
# =========================
Gs: Dict[str, nn.Module] = {}
w_avg: Dict[str, torch.Tensor] = {}
num_ws: Dict[str, int] = {}
w_dim:  Dict[str, int] = {}

for dom in selected_domains:
    pkl = domain_models[dom]
    print(f"Loading StyleGAN3 [{dom}] from {pkl}")
    with open(pkl, "rb") as f:
        G = legacy.load_network_pkl(f)["G_ema"].to(device).eval()
    Gs[dom]     = G
    num_ws[dom] = G.mapping.num_ws
    w_dim[dom]  = G.mapping.w_dim
    w_avg[dom]  = G.mapping.w_avg[None, :].to(device)  # [1, w_dim]

# Check w_dim consistency (StyleGAN3 public models are 512; assert if not)
w_dims = {w_dim[d] for d in selected_domains}
if len(w_dims) != 1:
    raise ValueError(f"Selected domains have different w_dim values: {w_dims}. "
                     "This script expects same w_dim (e.g., 512).")

# =========================
# Automatic fusion weights
# =========================
# Softmax over domain_scores for selected domains
scores_tensor = torch.tensor([domain_scores[d] for d in selected_domains], dtype=torch.float32)
weights = torch.softmax(scores_tensor / sim_temperature, dim=0)  # [D]
fusion_weights = {d: weights[i].item() for i, d in enumerate(selected_domains)}
print("Fusion weights:", {d: round(fusion_weights[d], 3) for d in selected_domains})

# =========================
# Stage 1: per-domain latent search (W+)
# =========================
cut_s1 = MakeCutouts(224, cutn=cutn_s1, cut_pow=cut_pow).to(device)

ws_best: Dict[str, torch.Tensor] = {}
for dom in selected_domains:
    G = Gs[dom]
    n_ws = num_ws[dom]
    w0 = w_avg[dom].unsqueeze(1).repeat(1, n_ws, 1).clone().requires_grad_(True)  # [1, n_ws, w_dim]
    opt = torch.optim.Adam([w0], lr=lr_s1, betas=(0.9, 0.999))

    best_loss = float("inf")
    best_w    = w0.detach().clone()

    for step in range(steps_s1):
        lr = cosine_lr(step, steps_s1, lr_s1, lr_s1/3)
        for g in opt.param_groups: g["lr"] = lr

        opt.zero_grad(set_to_none=True)
        img = synth(G, w0)                     # [1,3,H,W], [0,1]
        feats = clip_image_feats(img, cut_s1)  # [cutn,512]
        sim   = feats @ text_feat.T            # [cutn,1]
        sim   = sim.mean()                     # scalar
        # Loss: maximize sim -> minimize -sim
        loss  = -sim + lambda_w_avg * (w0 - w_avg[dom].unsqueeze(1)).pow(2).mean()
        loss.backward()
        opt.step()

        if loss.item() < best_loss:
            best_loss = loss.item()
            best_w    = w0.detach().clone()

        if step % save_every_s1 == 0 or step == steps_s1 - 1:
            print(f"[S1:{dom}] step={step:04d} loss={loss.item():.4f}")
            save_img(img, os.path.join(outdir, f"s1_{dom}_{step:04d}.png"))

    ws_best[dom] = best_w  # [1, n_ws, w_dim]

# =========================
# Stage 2: fusion (multi-base, alternating generators)
# =========================
# Choose a "target" num_ws to optimize in (we’ll use max to preserve detail from deeper nets)
target_num_ws = max(num_ws[d] for d in selected_domains)

# Build initial fused w as weighted sum (after aligning per-domain ws length)
with torch.no_grad():
    wf = 0.0
    for dom in selected_domains:
        w_aligned = resample_ws(ws_best[dom], target_num_ws)     # [1, target_num_ws, w_dim]
        wf = wf + w_aligned * fusion_weights[dom]
    w_fused = wf.clone().requires_grad_(True)                    # [1, target_num_ws, w_dim]

opt_fuse = torch.optim.Adam([w_fused], lr=lr_s2, betas=(0.9, 0.999))
cut_s2   = MakeCutouts(224, cutn=cutn_s2, cut_pow=cut_pow).to(device)

best_loss_s2 = float("inf")
best_img     = None

dom_cycle: List[str] = selected_domains[:]   # alternate base generators fairly

for step in range(steps_s2):
    # alternate base G to keep synthesis balanced across domains
    base_dom = dom_cycle[step % len(dom_cycle)]
    G_base   = Gs[base_dom]
    n_base   = num_ws[base_dom]

    opt_fuse.zero_grad(set_to_none=True)

    # align current fused w to base generator's layer count
    w_for_base = resample_ws(w_fused, n_base)    # [1, n_base, w_dim]
    img        = synth(G_base, w_for_base)       # [1,3,H,W]
    feats      = clip_image_feats(img, cut_s2)   # [cutn,512]
    sim        = feats @ text_feat.T             # [cutn,1]
    sim        = sim.mean()

    # Regularize towards each domain’s w_avg, weighted by fusion weight,
    # to keep realism and avoid drifting into artifacts.
    reg = 0.0
    for dom in selected_domains:
        reg += fusion_weights[dom] * (resample_ws(w_fused, num_ws[dom]) - w_avg[dom].unsqueeze(1)).pow(2).mean()

    loss = -sim + lambda_w_avg * reg
    loss.backward()
    opt_fuse.step()

    if step % save_every_s2 == 0 or step == steps_s2 - 1:
        print(f"[S2] step={step:04d} base={base_dom:10s} loss={loss.item():.4f}")
        save_img(img, os.path.join(outdir, f"s2_{step:04d}_{base_dom}.png"))

    if loss.item() < best_loss_s2:
        best_loss_s2 = loss.item()
        best_img     = img.detach().clone()

# =========================
# Save final image
# =========================
final_path = os.path.join(outdir, "final.png")
save_img(best_img, final_path)
print(f"Done. Final image → {final_path}")

