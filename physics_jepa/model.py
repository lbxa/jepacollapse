from functools import partial

from physics_jepa.utils.model_utils import ConvEncoder, ConvPredictor, ConvDecoder
from regularizers import BCS, vicreg_loss, vicreg_loss_3d, vicreg_loss_bcs

def get_model_and_loss_cnn(dims, num_res_blocks, num_frames, in_chans=2, sim_coeff=25, std_coeff=25, cov_coeff=1):
    encoder = ConvEncoder(
        dims=dims,
        in_chans=in_chans,
        num_res_blocks=num_res_blocks,
        num_frames=num_frames,
    )
    loss = partial(vicreg_loss_3d,
                sim_coeff=sim_coeff,
                std_coeff=std_coeff,
                cov_coeff=cov_coeff,
                n_chunks=5)
    predictor = ConvPredictor(dims=list(reversed(encoder.dims))[:2])
    
    return encoder, predictor, loss

def get_decoder(dims):
    return ConvDecoder(dims=dims)

def get_autoencoder(dims, in_chans=2):
    encoder = ConvEncoder(dims=dims, in_chans=in_chans)
    decoder = ConvDecoder(dims=list(reversed(dims)), out_chans=in_chans)
    return encoder, decoder
