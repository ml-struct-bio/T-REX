GUIDEFLIP_REVISION = "6fbb2fd48af208e2adc92901c90a97cbcd9cf252"

# Per-launch exploration choices. Native validation filters and target template
# remain fixed. These are hypotheses to qualify, not performance claims.
OBJECTIVE_PROFILES = {
    "native_v1": {},
    "interface_confidence_v1": {"loss": {"pae_inter": 0.15, "interface_ptm": 0.10}},
    "prior_favored_v1": {"retained_prior_weight": 0.20, "guidance_scale": 0.20},
}
