
import os
import json
import re
import argparse
import inspect
from functools import partial
from typing import Any, List, Union, Sequence, Dict

from tqdm import tqdm
from PIL import Image
import logging


import torch
import torch.nn.functional as F
from src.models.embedder.embedder import Embedder
from src.utils.utils import REPO_ROOT

logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s',
                    filename=os.path.join('debug', 'mmembed.log'),
                    filemode='a')




MODALITY_AGNOSTIC_MMEMBED_RETRIEVAL_INSTRUCTION = "Retrieve passage, table or image (maybe with a caption) that provides an answer to the given query."
MMEMBED_PATH = f"{REPO_ROOT}/models/MM-Embed"


def _patch_pack_image_features_api(model: Any) -> bool:
    pack_image_features = model.pack_image_features
    parameter = inspect.signature(pack_image_features).parameters.get(
        "vision_feature_select_strategy"
    )
    if parameter is None or parameter.default is not inspect.Parameter.empty:
        return False

    model.pack_image_features = partial(
        pack_image_features,
        vision_feature_select_strategy=model.config.vision_feature_select_strategy,
    )
    return True



class MMEmbed(Embedder):
    
    def __init__(self, 
        cuda_num, 
        show_progress = True
    ):
        
        self.mode = None
        self.model_path = MMEMBED_PATH
        self.cuda_num = cuda_num
        self.show_progress = show_progress
        
        return


    def load_model(self):

        from transformers import AutoModel
        import torch

        # Load in fp16 for ~2× speed/memory savings (retrieval ranking is
        # unchanged vs fp32). Avoid low_cpu_mem_usage=True — combined with a
        # size-mismatched vocab embedding it can leave params on the meta
        # device, which then crashes on .to(device).
        device = f"cuda:{self.cuda_num}"
        self.model = AutoModel.from_pretrained(
            self.model_path,
            trust_remote_code = True,
            torch_dtype = torch.float16,
        )
        _patch_pack_image_features_api(self.model)
        self.model.to(device)
        self.model.eval()
        print("Model loaded successfully.")

        return

    def load_tokenizer(self):
        from transformers import AutoProcessor

        print("Loading mmembed processor...")
        # Thường mmembed sử dụng AutoProcessor dưới nền
        processor = AutoProcessor.from_pretrained(
            self.model_path,
            trust_remote_code = True
        )
        
        # Ép biến self.tokenizer về đúng bộ tách từ text ẩn bên trong processor
        if hasattr(processor, 'tokenizer'):
            self.tokenizer = processor.tokenizer
        elif hasattr(processor, 'image_processor') and hasattr(processor, 'tokenizer'):
            self.tokenizer = processor.tokenizer
        else:
            # Nếu processor chính là tokenizer (tùy kiến trúc custom của mmembed)
            self.tokenizer = processor
            
        print("Tokenizer loaded successfully.")
        return
    
    
    def delete_model(self):
        self.model = None
        print("Model deleted successfully.")
        
        return

    def check_over_max_length(self, all_inputs, max_length, start_idx):
        # ======================================================================
        # 📊 KIỂM TRA VÀ IN RA DANH SÁCH CÁC DÒNG VƯỢT QUÁ MAX_LENGTH
        # ======================================================================
        # Tìm bộ tokenizer (thường nằm trong self.tokenizer hoặc self.model.tokenizer)

        self.load_tokenizer()
        
        if self.tokenizer is not None:
            logging.info("🔍 Đang kiểm tra độ dài token của toàn bộ corpus...")
            oversized_items = []
            
            for index, inp in enumerate(all_inputs):
                # Mã hóa chuỗi text để đếm số lượng token thực tế
                token_ids = self.tokenizer.encode(inp['txt'], add_special_tokens=True)
                token_len = len(token_ids)
                
                # Nếu vượt quá max_length, lưu lại thông tin để báo cáo
                if token_len > max_length:
                    oversized_items.append({
                        'actual_index': start_idx + index if start_idx else index,
                        'token_len': token_len,
                        'text_preview': inp['txt'][:100] + "..." # In thử 100 ký tự đầu
                    })
            
            # In kết quả báo cáo ra màn hình log
            if oversized_items:
                logging.warning(f"\n🚨 PHÁT HIỆN {len(oversized_items)} DÒNG CÓ ĐỘ DÀI VƯỢT QUÁ MAX_LENGTH ({max_length}):")
                logging.warning("=" * 80)
                for item in oversized_items:
                    logging.warning(
                        f"- Chỉ mục tổng: {item['actual_index']} | "
                        f"Độ dài thực tế: {item['token_len']} tokens\n"
                        f"  Nội dung: {item['text_preview']}\n"
                    )
                logging.warning("=" * 80)
            else:
                logging.info(f"✅ Tuyệt vời! Không có dòng nào vượt quá max_length ({max_length}).")
        else:
            logging.warning("⚠️ Không tìm thấy thuộc tính 'tokenizer' trong mô hình để đo độ dài.")
        
        return

    # def encode_queries(self, 
    #     queries: list[str],
    #     output_filepath: str,
    #     batch_size: int = 4,
    #     max_length: int = 256
    # ):
    #     query_dicts = [{'txt': q} for q in queries]

    #     query_embeddings_list = []
    #     for i in tqdm(range(0, len(query_dicts), batch_size), desc = "Encoding queries"):
    #         batch_queries = query_dicts[i : i + batch_size]
    #         with torch.no_grad():
    #             try:
    #                 # Use is_query = True for query encoding and pass the corresponding instruction.
    #                 outputs = self.model.encode(batch_queries, is_query = True, instruction = MODALITY_AGNOSTIC_MMEMBED_RETRIEVAL_INSTRUCTION, max_length = max_length)
    #                 batch_embeddings = outputs['hidden_states']
    #             except Exception as e:
    #                 print(f"Error during query encoding: {e}")
    #                 # Create a tensor of zeros for the failed batch; use the actual batch size.
    #                 batch_embeddings = torch.zeros((len(batch_queries), 4096), dtype=torch.float32).to('cuda:0')
    #             query_embeddings_list.append(batch_embeddings.cpu())
                
    #     query_embeddings = torch.cat(query_embeddings_list, dim=0)
        
    #     torch.save(query_embeddings, output_filepath)
        
    #     return query_embeddings

    # ------------------------------------------------------------------
    #  Text-only queries — one-by-one (no batching)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def encode_queries(
        self,
        queries: List[str],
        output_filepath: str | None = None,
        instruction: Union[str, Sequence[str]] = MODALITY_AGNOSTIC_MMEMBED_RETRIEVAL_INSTRUCTION,
        batch_size: int = 4,      # kept for API compatibility (ignored)
        max_length: int = 256,
    ) -> torch.Tensor:
        """
        Encode each query separately with MM-Embed.

        • `instruction` may be a single str (applied to every query) or a list
        of equal length.  Behaviour matches the old batched version.
        • Returns a CPU tensor of shape (len(queries) × 4096).
        • If `output_filepath` is provided, saves with torch.save().
        """
        if self.model is None:
            raise RuntimeError("Call `load_model()` before `encode_queries()`")

        # ── normalise instruction list ─────────────────────────────────
        if isinstance(instruction, str):
            instr_list = [instruction] * len(queries)
        else:
            if len(instruction) != len(queries):
                raise ValueError("`instruction` length must match `queries` length")
            instr_list = list(instruction)

        embed_dim = 4096
        embeddings: List[torch.Tensor] = []

        iterator = range(len(queries))
        if self.show_progress:
            iterator = tqdm(iterator, desc="EncodeQ-one-by-one")

        # ── encode each query on its own ───────────────────────────────
        for i in iterator:
            q      = queries[i]
            instr  = instr_list[i]

            # MM-Embed expects list[dict]; we give exactly one element.
            inp = [{"txt": q}]

            try:
                out   = self.model.encode(
                    inp,
                    is_query=True,
                    instruction=instr,
                    max_length=max_length,
                )
                emb = out["hidden_states"].squeeze(0).cpu()
            except Exception as e:
                print(f"❗ Encoding failed for query {i}: {e} – using zeros")
                emb = torch.zeros(embed_dim, dtype=torch.float32)

            embeddings.append(emb)

        tensor = torch.stack(embeddings, dim=0)

        # ── optional save ──────────────────────────────────────────────
        if output_filepath:
            torch.save(tensor, output_filepath)
            print(f"💾 Saved embeddings → {output_filepath}  shape={tensor.shape}")

        return tensor



    def encode_corpus(self, 
            data: dict[str, str], 
            out_embeddings_path: str,
            out_index_path: str,
            start_idx: int,
            end_idx: int,
            batch_size: int = 4,
            max_length: int = 256
        ):

        # Input: {
        #   ["id": id_1, "target": str_1], ...
        # }

        instruction = ""

        all_inputs = []
        idx_to_data_id = {}
        
        # Đảm bảo tokenizer đã được nạp để tính token count cho Dynamic Length
        if not hasattr(self, 'tokenizer') or self.tokenizer is None:
            self.load_tokenizer()

        for i, data_obj in enumerate(data):
            data_id = data_obj['id']
            data_txt = data_obj['target']["text"]
            image_paths = data_obj["target"]["images"]
            
            clean_text = data_txt.strip()

            image = None
            success = False
            for image_path in image_paths:
                try:
                    image = Image.open(image_path).convert("RGB")
                    success = True
                except Exception as e:
                    print(f"Warning: failed to load image at {image_path}: {e}")
                if success:
                    break

            # Đếm số lượng token để phục vụ tính Dynamic Max Length
            if hasattr(self, 'tokenizer') and self.tokenizer is not None:
                token_count = len(self.tokenizer.encode(clean_text, add_special_tokens=False))
            else:
                token_count = len(clean_text) // 4

            input_obj = {
                'txt': clean_text,
                'token_count': token_count,
                'has_img': image is not None
            }
            if image is not None: 
                input_obj['img'] = image
                
            all_inputs.append(input_obj)
            idx_to_data_id[i] = data_id
        
        if start_idx != None:
            end_idx = min(len(all_inputs), end_idx)
            all_inputs = all_inputs[start_idx : end_idx]
        else:
            all_inputs = all_inputs

        self.check_over_max_length(all_inputs, max_length, start_idx)
        
        # Batched encoding for corpus
        all_embeddings = []
        if self.show_progress:
            iterating = tqdm(range(0, len(all_inputs), batch_size))
        else:
            iterating = range(0, len(all_inputs), batch_size)
            
        for i in iterating:
            batch_inputs = all_inputs[i : i + batch_size]
            
            # =========================================================================
            # 🎯 TÍNH DYNAMIC MAX LENGTH CHO BATCH HIỆN TẠI
            # =========================================================================
            # Lấy độ dài token lớn nhất trong batch này
            max_tokens_in_batch = max(inp['token_count'] for inp in batch_inputs)
            
            # Nếu batch có chứa ảnh, đặt độ dài tối thiểu 256 để chứa Vision Tokens
            if any(inp['has_img'] for inp in batch_inputs):
                max_tokens_in_batch = max(max_tokens_in_batch, 256)
                
            # dynamic_max_len = max_tokens_in_batch + 16 (buffer), nhưng không vượt trần max_length
            dynamic_max_len = min(max_tokens_in_batch + 16, max_length)

            # Chuẩn hóa lại batch_inputs sạch (chỉ giữ 'txt' và 'img') truyền vào model
            model_batch_inputs = []
            for inp in batch_inputs:
                item_dict = {'txt': inp['txt']}
                if 'img' in inp:
                    item_dict['img'] = inp['img']
                model_batch_inputs.append(item_dict)

            with torch.no_grad():
                try:
                    logging.info(f"\n----- Batch từ {i} đến {i + len(batch_inputs)} | Dynamic Max Length: {dynamic_max_len} (Max limit: {max_length}) -----")
                    logging.info(f"batch_inputs: {model_batch_inputs}")
                    
                    # Truyền dynamic_max_len vào encode()
                    outputs = self.model.encode(model_batch_inputs, instruction = instruction, max_length = dynamic_max_len)
                    embeddings = outputs['hidden_states']
                except Exception as batch_error:
                    logging.error(f"[DEBUG] Phát hiện lỗi {batch_error}")
                    logging.error(f"\n[DEBUG] Phát hiện lỗi ở Batch từ chỉ mục {i} đến {i + len(batch_inputs)}. Tiến hành bóc tách từng dòng...")
                    
                    # Khởi tạo một danh sách để chứa vector của từng dòng trong batch lỗi này
                    backfill_embeddings = []
                    
                    # Duyệt qua từng dòng một trong batch bị lỗi
                    for sub_idx, single_input in enumerate(model_batch_inputs):
                        try:
                            # Chạy mô hình cho duy nhất 1 dòng này với dynamic_max_len
                            single_output = self.model.encode([single_input], instruction=instruction, max_length=dynamic_max_len)
                            single_emb = single_output['hidden_states']
                            backfill_embeddings.append(single_emb)
                        except Exception as single_error:
                            # 🎯 ĐÂY CHÍNH LÀ NƠI BẠN TÌM RA THỦ PHẠM!
                            actual_index = (start_idx if start_idx is not None else 0) + i + sub_idx
                            logging.info("-" * 60)
                            logging.error(f"🚨 PHÁT HIỆN DÒNG BỊ LỖI tại chỉ mục tổng: {actual_index}")
                            logging.error(f"Nội dung dòng lỗi: {single_input}")
                            logging.error(f"Chi tiết lỗi: {single_error}")
                            logging.info("-" * 60)
                            raise RuntimeError(
                                f"MM-Embed failed to encode corpus row {actual_index}"
                            ) from single_error
                    embeddings = torch.cat(backfill_embeddings, dim=0)
                    
                embeddings = embeddings.cpu()
                if not torch.isfinite(embeddings).all():
                    raise RuntimeError(
                        f"MM-Embed returned non-finite embeddings for batch starting at {i}"
                    )
                zero_rows = torch.linalg.vector_norm(
                    embeddings.float(), dim=1
                ) == 0
                if zero_rows.any():
                    raise RuntimeError(
                        f"MM-Embed returned {int(zero_rows.sum())} zero embeddings "
                        f"in batch starting at {i}"
                    )
                all_embeddings.append(embeddings)

            # 🧹 Giải phóng RAM của ảnh PIL ngay sau khi batch hoàn thành
            for inp in batch_inputs:
                if 'img' in inp and inp['img'] is not None:
                    try:
                        inp['img'].close()
                    except Exception:
                        pass

        all_embeddings = torch.cat(all_embeddings, dim = 0)
        
        # split `out_embeddings_path` by extension and base name
        # Add `start_idx-end_idx` to end of the base name
        if start_idx != None:
            final_embeddings_path = os.path.splitext(out_embeddings_path)[0] + f"_{start_idx}-{end_idx}" + os.path.splitext(out_embeddings_path)[1]
        else:
            final_embeddings_path = out_embeddings_path
        
        torch.save(all_embeddings, final_embeddings_path)
        with open(out_index_path, "w") as f:
            json.dump(idx_to_data_id, f, indent = 4)

        return all_embeddings






def parse_arguments():
    
    parser = argparse.ArgumentParser()
    
    parser.add_argument('--corpus_in_filepath',     type = str, required = False,       help = 'Path to input .tsv file')
    parser.add_argument('--out_embeddings_path',    type = str, required = False,       help = 'Path to save output .pt file')
    parser.add_argument('--out_index_path',         type = str, required = False,       help = 'Path to save output .pt file')
    parser.add_argument('--batch_size',             type = int, default  = 4,           help = 'Batch size for encoding')
    parser.add_argument('--max_length',             type = int, default  = 128,         help = 'CUDA device number')
    parser.add_argument('--offset',                 type = int, default  = 0,           help = 'Starting offset of the rows to process')
    parser.add_argument('--size',                   type = int, default  = 10000,       help = 'Number of rows to process')
    
    return parser.parse_args()



def main():
    
    args = parse_arguments()
    
    with open(args.corpus_in_filepath, 'r', encoding='utf-8') as f:
        corpus_data = json.load(f)
        
    mmembed = MMEmbed(0)
    
    mmembed.encode_corpus(
        data = corpus_data,
        out_embeddings_path = args.out_embeddings_path,
        out_index_path = args.out_index_path,
        start_idx = args.offset,
        end_idx = args.offset + args.size
    )
    
    return





if __name__ == '__main__':
    main()

