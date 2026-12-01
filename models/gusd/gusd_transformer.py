import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
from mmcv.runner import BaseModule, ModuleList
from mmcv.cnn import bias_init_with_prob, Scale
from mmcv.cnn.bricks.transformer import MultiheadAttention, FFN
from mmcv.ops import knn
from mmdet.models.utils.builder import TRANSFORMER
from ..bbox.utils import decode_bbox, decode_points, encode_points
from ..utils import inverse_sigmoid, DUMP
from .gusd_sampling import sampling_4d
from .hierarchy import GaussianHierarchy, slot_forward
from ..checkpoint import checkpoint as cp
from ..csrc.wrapper import MSMV_CUDA


@TRANSFORMER.register_module()
class GUSDTransformer(BaseModule):
    def __init__(self,
                 embed_dims,
                 num_frames=8,
                 num_views=6,
                 num_points=4,
                 num_layers=6,
                 num_levels=4,
                 num_groups=4,
                 num_refines=[1, 2, 4, 8, 16, 32],
                 num_pt_channels=32,
                 num_classes=17,
                 scales=[1.0],
                 pc_range=[],
                 output_all_gs=False,
                 output_node_features=False,
                 use_gs_param_encoder=False,
                 use_explicit_parent=True,
                 use_node_hidden=True,
                 sibling_attention_mode="sibling_only",
                 group_readout_mode="cross_attention",
                 debug=False,
                 init_cfg=None):
        assert init_cfg is None, 'To prevent abnormal initialization ' \
                            'behavior, init_cfg is not allowed to be set'
        super().__init__(init_cfg=init_cfg)

        self.embed_dims = embed_dims
        self.pc_range = pc_range
        self.num_refines = num_refines
        self.num_pt_channels = num_pt_channels
        self.num_classes = num_classes
        self.num_layers = num_layers
        self.debug = debug
        self.output_node_features = output_node_features

        self.decoder = GUSDTransformerDecoder(
            embed_dims, num_frames, num_views, num_points, num_layers, num_levels,
            num_refines, num_groups, num_pt_channels, num_classes, scales, pc_range=pc_range,
            output_all_gs=output_all_gs, use_gs_param_encoder=use_gs_param_encoder,
            use_explicit_parent=use_explicit_parent, use_node_hidden=use_node_hidden,
            sibling_attention_mode=sibling_attention_mode, group_readout_mode=group_readout_mode,
            debug=debug)

    @torch.no_grad()
    def init_weights(self):
        self.decoder.init_weights()

    def forward(self, query_points, query_feat, mlvl_feats, img_metas):
        cls_scores, refine_pts = self.decoder(
            query_points, query_feat, mlvl_feats, img_metas)

        # cls_scores[i] is either None or (gs_params, semantics) tuple
        cls_scores = [
            None if s is None else (
                torch.nan_to_num(s[0]),  # gs_params
                torch.nan_to_num(s[1])   # semantics
            ) + ((torch.nan_to_num(s[2]),) if self.output_node_features else ())
            for s in cls_scores
        ]
        refine_pts = [None if p is None else torch.nan_to_num(p) for p in refine_pts]

        return cls_scores, refine_pts


class GUSDTransformerDecoder(BaseModule):
    def __init__(self,
                 embed_dims,
                 num_frames=8,
                 num_views=6,
                 num_points=4,
                 num_layers=6,
                 num_levels=4,
                 num_refines=16,
                 num_groups=4,
                 num_pt_channels=32,
                 num_classes=17,
                 scales=[1.0],
                 pc_range=[],
                 output_all_gs=False,
                 use_gs_param_encoder=False,
                 use_explicit_parent=True,
                 use_node_hidden=True,
                 sibling_attention_mode="sibling_only",
                 group_readout_mode="cross_attention",
                 debug=False,
                 init_cfg=None):
        super().__init__(init_cfg)
        self.num_layers = num_layers
        self.pc_range = pc_range
        self.num_frames = num_frames
        self.num_views = num_views
        self.num_groups = num_groups
        self.debug = debug

        if len(scales) == 1:
            scales = scales * num_layers
        if not isinstance(num_refines, list):
            num_refines = [num_refines]
        if len(num_refines) == 1:
            num_refines = num_refines * num_layers
        if len(num_refines) != num_layers or len(scales) != num_layers:
            raise ValueError("num_refines and scales must match num_layers")
        before_refines = [1] + num_refines
        self.use_node_hidden = use_node_hidden
        if use_node_hidden:
            self.root_proj = nn.Linear(embed_dims, embed_dims)
            self.root_embed = nn.Parameter(torch.zeros(embed_dims))
            self.root_norm = nn.LayerNorm(embed_dims)

        # params are shared across all decoder layers
        self.decoder_layers = ModuleList()
        # self.pt_feat_branch = nn.Linear(embed_dims, num_pt_channels * num_refines[-1])
        for i in range(num_layers):
            self.decoder_layers.append(
                GUSDTransformerDecoderLayer(
                    embed_dims, num_frames, num_views, num_points, num_levels,
                    num_groups, num_pt_channels, num_refines[i], before_refines[i],
                    num_classes=num_classes,
                    last_layer=i==num_layers-1, scale=scales[i], pc_range=pc_range,
                    output_all_gs=output_all_gs, use_gs_param_encoder=use_gs_param_encoder,
                    use_explicit_parent=use_explicit_parent, use_node_hidden=use_node_hidden,
                    sibling_attention_mode=sibling_attention_mode,
                    group_readout_mode=group_readout_mode)
            )

    @torch.no_grad()
    def init_weights(self):
        self.decoder_layers.init_weights()

    def forward(self, query_points, query_feat, mlvl_feats, img_metas):
        cls_scores, refine_pts = [], []

        # organize projections matrix and copy to CUDA
        ego2img = np.asarray([m['ego2img'] for m in img_metas]).astype(np.float32)
        ego2img = query_feat.new_tensor(ego2img) # [B, N, 4, 4]
        ego2occ = np.asarray([m['ego2occ'] for m in img_metas]).astype(np.float32)
        occ2ego = torch.inverse(query_feat.new_tensor(ego2occ))
        occ2ego = occ2ego[:, None].expand_as(ego2img)
        occ2img = ego2img @ occ2ego

        # group image features in advance for sampling, see `sampling_4d` for more details
        for lvl, feat in enumerate(mlvl_feats):
            B, TN, GC, H, W = feat.shape  # [B, TN, GC, H, W]
            N, T, G, C = self.num_views, self.num_frames, self.num_groups, GC//self.num_groups
            assert T*N == TN
            feat = feat.reshape(B, T, N, G, C, H, W)

            if MSMV_CUDA:  # Our CUDA operator requires channel_last
                feat = feat.permute(0, 1, 3, 2, 5, 6, 4)  # [B, T, G, N, H, W, C]
                feat = feat.reshape(B*T*G, N, H, W, C)
            else:  # Torch's grid_sample requires channel_first
                feat = feat.permute(0, 1, 3, 4, 2, 5, 6)  # [B, T, G, C, N, H, W]
                feat = feat.reshape(B*T*G, C, N, H, W)

            mlvl_feats[lvl] = feat.contiguous()

        node_feat = None
        for i, decoder_layer in enumerate(self.decoder_layers):
            DUMP.stage_count = i

            query_points = query_points.detach()
            if node_feat is None:
                node_feat = (self.root_norm(self.root_proj(query_feat) + self.root_embed)
                             if self.use_node_hidden else query_feat).unsqueeze(2)
            query_feat, node_feat, cls_score, query_points = decoder_layer(
                query_points, query_feat, node_feat, mlvl_feats, occ2img, img_metas)

            cls_scores.append(cls_score)
            refine_pts.append(query_points)
        
        return cls_scores, refine_pts


class GUSDTransformerDecoderLayer(BaseModule):
    def __init__(self,
                 embed_dims,
                 num_frames=8,
                 num_views=6,
                 num_points=4,
                 num_levels=4,
                 num_groups=4,
                 num_pt_channels=32,
                 num_refines=16,
                 last_refines=16,
                 num_cls_fcs=2,
                 num_reg_fcs=2,
                 num_classes=17,
                 last_layer=False,
                 scale=1.0,
                 pc_range=[],
                 output_all_gs=False,
                 use_gs_param_encoder=False,
                 use_explicit_parent=True,
                 use_node_hidden=True,
                 sibling_attention_mode="sibling_only",
                 group_readout_mode="cross_attention",
                 init_cfg=None):
        super().__init__(init_cfg)

        self.embed_dims = embed_dims
        self.pc_range = pc_range
        self.num_points = num_points
        self.num_refines = num_refines
        self.last_refines = last_refines
        self.last_layer = last_layer
        self.scale = scale
        self.num_classes = num_classes
        self.output_all_gs = output_all_gs
        self.use_explicit_parent = use_explicit_parent
        self.hierarchy = GaussianHierarchy(
            embed_dims, last_refines, num_refines, use_node_hidden=use_node_hidden,
            sibling_attention_mode=sibling_attention_mode,
            group_readout_mode="none" if last_layer else group_readout_mode)

        # Gaussian attribute dimensions
        self.ga_scale_dim = 3       # scale x, y, z
        self.ga_rot_dim = 4         # rotation quaternion w, x, y, z
        self.ga_opa_dim = 1         # opacity
        self.ga_geom_dim = self.ga_scale_dim + self.ga_rot_dim + self.ga_opa_dim  # = 8

        self.position_encoder = nn.Sequential(
            nn.Linear(3 * self.last_refines, self.embed_dims), 
            nn.LayerNorm(self.embed_dims),
            nn.ReLU(inplace=True),
            nn.Linear(self.embed_dims, self.embed_dims),
            nn.LayerNorm(self.embed_dims),
            nn.ReLU(inplace=True),
        )

        if (not self.last_layer) and use_gs_param_encoder:
            self.gs_param_encoder = nn.Sequential(
                nn.Linear((self.ga_geom_dim + self.num_classes) * self.num_refines, self.embed_dims),
                nn.LayerNorm(self.embed_dims),
                nn.ReLU(inplace=True),
                nn.Linear(self.embed_dims, self.embed_dims),
                nn.LayerNorm(self.embed_dims),
                nn.ReLU(inplace=True),
            )
        else:
            self.gs_param_encoder = None


        self.self_attn = GUSDSelfAttention(
            embed_dims, num_heads=8, dropout=0.1, pc_range=pc_range)
        self.sampling = GUSDSampling(embed_dims, num_frames=num_frames, num_views=num_views,
                                     num_groups=num_groups, num_points=num_points, 
                                     num_levels=num_levels, pc_range=pc_range)
        self.mixing = AdaptiveMixing(in_dim=embed_dims, in_points=num_points * num_frames,
                                     n_groups=num_groups, out_points=32)
        self.ffn = FFN(embed_dims, feedforward_channels=512, ffn_drop=0.1)

        self.norm1 = nn.LayerNorm(embed_dims)
        self.norm2 = nn.LayerNorm(embed_dims)
        self.norm3 = nn.LayerNorm(embed_dims)

        cls_branch = []
        for _ in range(num_cls_fcs):
            cls_branch.append(nn.Linear(self.embed_dims, self.embed_dims))
            cls_branch.append(nn.LayerNorm(self.embed_dims))
            cls_branch.append(nn.ReLU(inplace=True))
        # Output: (ga_geom_dim + num_classes) per refinement, for Gaussian Splatting
        cls_branch.append(nn.Linear(self.embed_dims, (self.ga_geom_dim + num_classes) * self.num_refines))
        self.cls_branch = nn.Sequential(*cls_branch)

        reg_branch = []
        for _ in range(num_reg_fcs):
            reg_branch.append(nn.Linear(self.embed_dims, self.embed_dims))
            reg_branch.append(nn.ReLU(inplace=True))
        reg_branch.append(nn.Linear(self.embed_dims, 3 * self.num_refines))
        self.reg_branch = nn.Sequential(*reg_branch)

    @torch.no_grad()
    def init_weights(self):
        self.self_attn.init_weights()
        self.sampling.init_weights()
        self.mixing.init_weights()
        if self.gs_param_encoder is not None:
            for m in self.gs_param_encoder.modules():
                if isinstance(m, nn.Linear):
                    nn.init.zeros_(m.weight)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

    def refine_points(self, points_proposal, points_delta):
        B, Q = points_delta.shape[:2]
        points_delta = points_delta.reshape(B, Q, self.num_refines, 3)

        points_proposal = decode_points(points_proposal, self.pc_range)
        if self.use_explicit_parent:
            points_proposal = points_proposal[:, :, self.hierarchy.parent_index, :]
        else:
            points_proposal = points_proposal.mean(dim=2, keepdim=True)
        new_points = points_proposal + points_delta
        return encode_points(new_points, self.pc_range)

    def forward(self, query_points, query_feat, node_feat, mlvl_feats, occ2img, img_metas):
        """
        query_points: [B, Q, 3] [x, y, z]
        """
        query_pos = self.position_encoder(query_points.flatten(2, 3))
        query_feat = query_feat + query_pos

        sampled_feat = self.sampling(
            query_points, query_feat, mlvl_feats, occ2img, img_metas)
        query_feat = self.norm1(self.mixing(sampled_feat, query_feat))
        query_feat = self.norm2(self.self_attn(query_points, query_feat))
        query_feat = self.norm3(self.ffn(query_feat))

        group_out, node_feat = self.hierarchy(query_feat, node_feat)
        B, Q = query_points.shape[:2]
        reg_offset = self.scale * slot_forward(self.reg_branch, node_feat, 3)
        refine_pt = self.refine_points(query_points, reg_offset)

        cls_score = None
        if self.training or self.last_layer or self.output_all_gs:
            raw_output = slot_forward(self.cls_branch, node_feat, self.ga_geom_dim + self.num_classes)
            raw_output = raw_output.reshape(B, Q, self.num_refines, self.ga_geom_dim + self.num_classes)
            gs_params = raw_output[..., :self.ga_geom_dim]   # (B, Q, R, 8)
            semantics = raw_output[..., self.ga_geom_dim:]   # (B, Q, R, C)
            cls_score = (gs_params, semantics, node_feat)  # optional feature exposure by caller

            # 在当前层结尾编码输出 GS 属性, 注入 query_feat 传递给下一层
            # GSPE
            if (not self.last_layer) and self.gs_param_encoder is not None:
                gs_flatten = torch.cat([gs_params, semantics], dim=-1).flatten(2, 3)  # (B, Q, R*(8+C))
                gs_feat = self.gs_param_encoder(gs_flatten.detach())
                group_out = group_out + gs_feat

        return group_out, node_feat, cls_score, refine_pt


class GUSDSelfAttention(BaseModule):
    """Scale-adaptive Self Attention"""
    def __init__(self, 
                 embed_dims=256,
                 num_heads=8,
                 dropout=0.1,
                 pc_range=[],
                 init_cfg=None):
        super().__init__(init_cfg)
        self.pc_range = pc_range

        self.attention = MultiheadAttention(embed_dims, num_heads, dropout, batch_first=True)
        self.gen_tau = nn.Linear(embed_dims, num_heads)

    @torch.no_grad()
    def init_weights(self):
        nn.init.zeros_(self.gen_tau.weight)
        nn.init.uniform_(self.gen_tau.bias, 0.0, 2.0)

    def inner_forward(self, query_points, query_feat):
        """
        query_points: [B, Q, 6]
        query_feat: [B, Q, C]
        """
        dist = self.calc_points_dists(query_points)
        tau = self.gen_tau(query_feat)  # [B, Q, 8]

        if DUMP.enabled:
            torch.save(tau.cpu(), '{}/sasa_tau_stage{}.pth'.format(DUMP.out_dir, DUMP.stage_count))

        tau = tau.permute(0, 2, 1)  # [B, 8, Q]
        attn_mask = dist[:, None, :, :] * tau[..., None]  # [B, 8, Q, Q]

        attn_mask = attn_mask.flatten(0, 1)  # [Bx8, Q, Q]
        return self.attention(query_feat, attn_mask=attn_mask)

    def forward(self, query_points, query_feat):
        if self.training and query_feat.requires_grad:
            return cp(self.inner_forward, query_points, query_feat,
                      use_reentrant=False)
        else:
            return self.inner_forward(query_points, query_feat)

    @torch.no_grad()
    def calc_points_dists(self, points):
        points = decode_points(points, self.pc_range)
        points = points.mean(dim=2)
        dist = torch.norm(points.unsqueeze(-2) - points.unsqueeze(-3), dim=-1)
        return -dist


class GUSDSampling(BaseModule):
    """Adaptive Spatio-temporal Sampling"""
    def __init__(self,
                 embed_dims=256,
                 num_frames=4,
                 num_views=6,
                 num_groups=4,
                 num_points=8,
                 num_levels=4,
                 pc_range=[],
                 init_cfg=None):
        super().__init__(init_cfg)

        self.num_frames = num_frames
        self.num_points = num_points
        self.num_views = num_views
        self.num_groups = num_groups
        self.num_levels = num_levels
        self.pc_range = pc_range

        self.sampling_prototype = nn.Embedding(num_groups * num_points, 3)
        self.sampling_offset = nn.Linear(embed_dims, num_groups * num_points * 3)
        self.scale_weights = nn.Linear(embed_dims, num_groups * num_points * num_levels)

    def init_weights(self):
        bias = self.sampling_offset.bias.data.view(self.num_groups * self.num_points, 3)
        nn.init.normal_(self.sampling_prototype.weight, mean=0, std=1)
        nn.init.zeros_(self.sampling_offset.weight)
        nn.init.uniform_(bias[:, 0:3], -0.5, 0.5)

    def inner_forward(self, query_points, query_feat, mlvl_feats, occ2img, img_metas):
        '''
        query_points: [B, Q, 6]
        query_feat: [B, Q, C]
        '''
        B, Q = query_points.shape[:2]
        image_h, image_w, _ = img_metas[0]['img_shape'][0]

        # query points
        query_points = decode_points(query_points, self.pc_range)
        if query_points.shape[2] == 1:
            query_center = query_points
            query_scale = torch.ones_like(query_center)
        else:
            query_center = query_points.mean(dim=2, keepdim=True)
            query_scale = query_points.std(dim=2, keepdim=True)

        # sampling offset of all frames
        sampling_offset = self.sampling_offset(query_feat)
        sampling_offset = sampling_offset.view(B, Q, -1, 3)

        prototype = self.sampling_prototype.weight[None, None, ...].repeat(B, Q, 1, 1)
        sampling_points = query_center + prototype * query_scale + sampling_offset
        sampling_points = sampling_points.view(B, Q, self.num_groups, self.num_points, 3)
        sampling_points = sampling_points.reshape(B, Q, 1, self.num_groups, self.num_points, 3)
        sampling_points = sampling_points.expand(B, Q, self.num_frames, self.num_groups, self.num_points, 3)

        # scale weights
        scale_weights = self.scale_weights(query_feat).view(B, Q, self.num_groups, 1, self.num_points, self.num_levels)
        scale_weights = torch.softmax(scale_weights, dim=-1)
        scale_weights = scale_weights.expand(B, Q, self.num_groups, self.num_frames, self.num_points, self.num_levels)

        # sampling
        sampled_feats = sampling_4d(
            sampling_points,
            mlvl_feats,
            scale_weights,
            occ2img,
            image_h, image_w,
            self.num_views
        )  # [B, Q, G, FP, C]

        return sampled_feats

    def forward(self, query_points, query_feat, mlvl_feats, occ2img, img_metas):
        if self.training and query_feat.requires_grad:
            return cp(self.inner_forward, query_points, query_feat, mlvl_feats,
                      occ2img, img_metas, use_reentrant=False)
        else:
            return self.inner_forward(query_points, query_feat, mlvl_feats,
                                      occ2img, img_metas)


class AdaptiveMixing(nn.Module):
    """Adaptive Mixing"""
    def __init__(self, in_dim, in_points, n_groups=1, query_dim=None, out_dim=None, out_points=None):
        super().__init__()

        out_dim = out_dim if out_dim is not None else in_dim
        out_points = out_points if out_points is not None else in_points
        query_dim = query_dim if query_dim is not None else in_dim

        self.query_dim = query_dim
        self.in_dim = in_dim
        self.in_points = in_points
        self.n_groups = n_groups
        self.out_dim = out_dim
        self.out_points = out_points

        self.eff_in_dim = in_dim // n_groups
        self.eff_out_dim = out_dim // n_groups

        self.m_parameters = self.eff_in_dim * self.eff_out_dim
        self.s_parameters = self.in_points * self.out_points
        self.total_parameters = self.m_parameters + self.s_parameters

        self.parameter_generator = nn.Linear(self.query_dim, self.n_groups * self.total_parameters)
        self.out_proj = nn.Linear(self.eff_out_dim * self.out_points * self.n_groups, self.query_dim)
        self.act = nn.ReLU(inplace=True)

    @torch.no_grad()
    def init_weights(self):
        nn.init.zeros_(self.parameter_generator.weight)

    def inner_forward(self, x, query):
        B, Q, G, P, C = x.shape
        assert G == self.n_groups
        assert P == self.in_points
        assert C == self.eff_in_dim

        '''generate mixing parameters'''
        params = self.parameter_generator(query)
        params = params.reshape(B*Q, G, -1)
        out = x.reshape(B*Q, G, P, C)

        M, S = params.split([self.m_parameters, self.s_parameters], 2)
        M = M.reshape(B*Q, G, self.eff_in_dim, self.eff_out_dim)
        S = S.reshape(B*Q, G, self.out_points, self.in_points)

        '''adaptive channel mixing'''
        out = torch.matmul(out, M)
        out = F.layer_norm(out, [out.size(-2), out.size(-1)])
        out = self.act(out)

        '''adaptive point mixing'''
        out = torch.matmul(S, out)  # implicitly transpose and matmul
        out = F.layer_norm(out, [out.size(-2), out.size(-1)])
        out = self.act(out)

        '''linear transfomation to query dim'''
        out = out.reshape(B, Q, -1)
        out = self.out_proj(out)
        out = query + out

        return out

    def forward(self, x, query):
        if self.training and x.requires_grad:
            return cp(self.inner_forward, x, query, use_reentrant=False)
        else:
            return self.inner_forward(x, query)
