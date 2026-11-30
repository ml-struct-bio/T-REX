ESM_REVISION = "43b4548b86762edfa747b07d5f440aad3c33acee"
HERO_CRITICS = (
    "ESMFold2-Experimental-Fast", "ESMFold2-Experimental-Fast-Cutoff2025",
    "ESMFold2-Experimental", "ESMFold2-Experimental-Cutoff2025",
)
INVERSION_MODELS = HERO_CRITICS[:2]
SCALING_CRITICS = tuple(
    f"ESMFold2-Experimental-Fast-base{size}-step{step}k"
    for size in ("300M", "600M", "6B")
    for step in ("250", "500", "750", "1000", "1500")
)
FOLD_PROTOCOL = dict(num_loops=20, num_sampling_steps=200,
                     num_diffusion_samples=1, lm_dropout=0.3)
