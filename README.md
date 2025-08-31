Bridge the gap between GAN efficiency and text-prompt flexibility. 
StyleGAN3 produces sharp and realistic images but it struggles with prompts that mix elements from different domains. 

This work combines the strengths of both:
1. Using multiple pretrained StyleGAN3 models across various domains.
2. Guiding them with CLIP for latent space optimization.
3. Finally applying an adaptive fusion mechanism where CLIP decides blending
weights automatically.
