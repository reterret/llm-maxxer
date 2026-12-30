//! Clean-room GGUF v2/v3 parser supporting multi-part shard discovery with zero tensor RAM load.

use lmx_core::QuantType;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    U64(u64),
    I64(i64),
    F64(f64),
    ArrayU32(Vec<u32>),
    ArrayI32(Vec<i32>),
    ArrayU64(Vec<u64>),
    ArrayF32(Vec<f32>),
    ArrayBool(Vec<bool>),
    ArrayStr(Vec<String>),
    /// Large/skip arrays we don't need in RAM (e.g. rarely used metadata).
    ArraySkipped { elem_type: u32, len: u64 },
}

impl GgufValue {
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U8(v) => Some(v as u64),
            Self::I8(v) if v >= 0 => Some(v as u64),
            Self::U16(v) => Some(v as u64),
            Self::I16(v) if v >= 0 => Some(v as u64),
            Self::U32(v) => Some(v as u64),
            Self::I32(v) if v >= 0 => Some(v as u64),
            Self::U64(v) => Some(v),
            Self::I64(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }

    pub fn as_usize(&self) -> Option<usize> {
        self.as_u64().map(|v| v as usize)
    }

    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::F32(v) => Some(v),
            Self::F64(v) => Some(v as f32),
            Self::U32(v) => Some(v as f32),
            Self::I32(v) => Some(v as f32),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(v) => Some(v),
            Self::U8(v) => Some(v != 0),
            Self::U32(v) => Some(v != 0),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_i32_vec(&self) -> Option<Vec<i32>> {
        match self {
            Self::ArrayI32(v) => Some(v.clone()),
            Self::ArrayU32(v) => Some(v.iter().map(|&x| x as i32).collect()),
            Self::ArrayU64(v) => Some(v.iter().map(|&x| x as i32).collect()),
            Self::I32(v) => Some(vec![*v]),
            Self::U32(v) => Some(vec![*v as i32]),
            _ => None,
        }
    }

    pub fn as_f32_vec(&self) -> Option<Vec<f32>> {
        match self {
            Self::ArrayF32(v) => Some(v.clone()),
            Self::ArrayU32(v) => Some(v.iter().map(|&x| x as f32).collect()),
            Self::ArrayI32(v) => Some(v.iter().map(|&x| x as f32).collect()),
            Self::F32(v) => Some(vec![*v]),
            Self::F64(v) => Some(vec![*v as f32]),
            _ => None,
        }
    }

    pub fn as_u64_vec(&self) -> Option<Vec<u64>> {
        match self {
            Self::ArrayU64(v) => Some(v.clone()),
            Self::ArrayU32(v) => Some(v.iter().map(|&x| x as u64).collect()),
            Self::ArrayI32(v) => Some(v.iter().map(|&x| x as u64).collect()),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<usize>,
    pub raw_type: u32,
    pub quant: Option<QuantType>,
    pub shard_idx: usize,
    /// Absolute byte offset from the start of `shard_paths[shard_idx]`.
    pub file_offset: u64,
    pub byte_len: u64,
}

impl TensorInfo {
    pub fn n_elems(&self) -> u64 {
        self.dims.iter().copied().fold(1u64, |a, b| a.saturating_mul(b as u64))
    }

    pub fn require_quant(&self) -> Result<QuantType, String> {
        self.quant.ok_or_else(|| {
            format!("tensor '{}' uses unsupported ggml quant type {}", self.name, self.raw_type)
        })
    }
}

pub struct GgufFile {
    pub version: u32,
    pub shard_paths: Vec<PathBuf>,
    pub kv: HashMap<String, GgufValue>,
    pub tensors: Vec<TensorInfo>,
    pub tensor_map: HashMap<String, usize>,
    pub total_tensor_bytes: u64,
}

fn read_u8(r: &mut impl Read) -> Result<u8, String> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b).map_err(|e| format!("gguf eof: {e}"))?;
    Ok(b[0])
}
fn read_i8(r: &mut impl Read) -> Result<i8, String> {
    Ok(read_u8(r)? as i8)
}
fn read_u16(r: &mut impl Read) -> Result<u16, String> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b).map_err(|e| format!("gguf eof: {e}"))?;
    Ok(u16::from_le_bytes(b))
}
fn read_i16(r: &mut impl Read) -> Result<i16, String> {
    Ok(read_u16(r)? as i16)
}
fn read_u32(r: &mut impl Read) -> Result<u32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| format!("gguf eof: {e}"))?;
    Ok(u32::from_le_bytes(b))
}
fn read_i32(r: &mut impl Read) -> Result<i32, String> {
    Ok(read_u32(r)? as i32)
}
fn read_u64(r: &mut impl Read) -> Result<u64, String> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(|e| format!("gguf eof: {e}"))?;
    Ok(u64::from_le_bytes(b))
}
fn read_i64(r: &mut impl Read) -> Result<i64, String> {
    Ok(read_u64(r)? as i64)
}
fn read_f32(r: &mut impl Read) -> Result<f32, String> {
    Ok(f32::from_bits(read_u32(r)?))
}
fn read_f64(r: &mut impl Read) -> Result<f64, String> {
    Ok(f64::from_bits(read_u64(r)?))
}
fn read_string(r: &mut impl Read, max_len: usize) -> Result<String, String> {
    let n = read_u64(r)?;
    if n > max_len as u64 {
        return Err(format!("gguf string length {n} exceeds safety cap {max_len}"));
    }
    let mut buf = vec![0u8; n as usize];
    r.read_exact(&mut buf).map_err(|e| format!("gguf string eof: {e}"))?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn scalar_elem_size(t: u32) -> Option<u64> {
    match t {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4 | 5 | 6 => Some(4),
        10 | 11 | 12 => Some(8),
        _ => None,
    }
}

fn read_value(r: &mut (impl Read + Seek), t: u32, key: &str) -> Result<GgufValue, String> {
    match t {
        0 => Ok(GgufValue::U8(read_u8(r)?)),
        1 => Ok(GgufValue::I8(read_i8(r)?)),
        2 => Ok(GgufValue::U16(read_u16(r)?)),
        3 => Ok(GgufValue::I16(read_i16(r)?)),
        4 => Ok(GgufValue::U32(read_u32(r)?)),
        5 => Ok(GgufValue::I32(read_i32(r)?)),
        6 => Ok(GgufValue::F32(read_f32(r)?)),
        7 => Ok(GgufValue::Bool(read_u8(r)? != 0)),
        8 => Ok(GgufValue::Str(read_string(r, 16 * 1024 * 1024)?)),
        10 => Ok(GgufValue::U64(read_u64(r)?)),
        11 => Ok(GgufValue::I64(read_i64(r)?)),
        12 => Ok(GgufValue::F64(read_f64(r)?)),
        9 => {
            let et = read_u32(r)?;
            let len = read_u64(r)?;
            let keep_tok = key.starts_with("tokenizer.ggml.");
            match et {
                4 if len <= 1_048_576 => {
                    let mut v = Vec::with_capacity(len as usize);
                    for _ in 0..len {
                        v.push(read_u32(r)?);
                    }
                    Ok(GgufValue::ArrayU32(v))
                }
                5 if len <= 1_048_576 => {
                    let mut v = Vec::with_capacity(len as usize);
                    for _ in 0..len {
                        v.push(read_i32(r)?);
                    }
                    Ok(GgufValue::ArrayI32(v))
                }
                10 if len <= 1_048_576 => {
                    let mut v = Vec::with_capacity(len as usize);
                    for _ in 0..len {
                        v.push(read_u64(r)?);
                    }
                    Ok(GgufValue::ArrayU64(v))
                }
                6 if len <= 1_048_576 => {
                    let mut v = Vec::with_capacity(len as usize);
                    for _ in 0..len {
                        v.push(read_f32(r)?);
                    }
                    Ok(GgufValue::ArrayF32(v))
                }
                7 if len <= 1_048_576 => {
                    let mut v = Vec::with_capacity(len as usize);
                    for _ in 0..len {
                        v.push(read_u8(r)? != 0);
                    }
                    Ok(GgufValue::ArrayBool(v))
                }
                8 if (keep_tok && len <= 1_000_000) || len <= 16_384 => {
                    let mut v = Vec::with_capacity(len as usize);
                    for _ in 0..len {
                        v.push(read_string(r, 65536)?);
                    }
                    Ok(GgufValue::ArrayStr(v))
                }
                8 => {
                    for _ in 0..len {
                        let sl = read_u64(r)?;
                        r.seek(SeekFrom::Current(sl as i64)).map_err(|e| e.to_string())?;
                    }
                    Ok(GgufValue::ArraySkipped { elem_type: et, len })
                }
                _ => {
                    if let Some(es) = scalar_elem_size(et) {
                        r.seek(SeekFrom::Current((len.saturating_mul(es)) as i64))
                            .map_err(|e| e.to_string())?;
                        Ok(GgufValue::ArraySkipped { elem_type: et, len })
                    } else {
                        Err(format!("unsupported gguf array element type {et} for key {key}"))
                    }
                }
            }
        }
        _ => Err(format!("unsupported gguf value type {t} for key {key}")),
    }
}

fn discover_shards(path: &Path) -> Vec<PathBuf> {
    let fname = match path.file_name().and_then(|s| s.to_str()) {
        Some(s) => s,
        None => return vec![path.to_path_buf()],
    };
    // Pattern: <prefix>-00001-of-0000N.gguf
    if let Some(of_pos) = fname.rfind("-of-") {
        if let Some(suffix) = fname[of_pos + 4..].strip_suffix(".gguf") {
            if let Ok(total) = suffix.parse::<usize>() {
                if total >= 2 && of_pos >= 6 && fname.as_bytes()[of_pos - 6] == b'-' {
                    let prefix = &fname[..of_pos - 5];
                    let parent = path.parent().unwrap_or_else(|| Path::new("."));
                    let mut list = Vec::with_capacity(total);
                    let mut ok = true;
                    for i in 1..=total {
                        let p = parent.join(format!("{prefix}{i:05}-of-{total:05}.gguf"));
                        if !p.exists() {
                            ok = false;
                            break;
                        }
                        list.push(p);
                    }
                    if ok {
                        return list;
                    }
                }
            }
        }
    }
    vec![path.to_path_buf()]
}

impl GgufFile {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, String> {
        let first = path.as_ref();
        let shard_paths = discover_shards(first);

        let mut kv = HashMap::new();
        let mut tensors = Vec::new();
        let mut tensor_map = HashMap::new();
        let mut version = 3u32;
        let mut total_tensor_bytes = 0u64;

        for (shard_idx, sp) in shard_paths.iter().enumerate() {
            let file = File::open(sp)
                .map_err(|e| format!("failed to open {}: {e}", sp.display()))?;
            let file_len = file.metadata().map_err(|e| e.to_string())?.len();
            let mut r = BufReader::with_capacity(256 * 1024, file);

            let mut magic = [0u8; 4];
            r.read_exact(&mut magic).map_err(|e| format!("bad gguf header: {e}"))?;
            if &magic != b"GGUF" {
                return Err(format!("{} is not a GGUF file (magic {:?})", sp.display(), magic));
            }
            let ver = read_u32(&mut r)?;
            if ver != 2 && ver != 3 {
                return Err(format!("unsupported GGUF version {ver}"));
            }
            if shard_idx == 0 {
                version = ver;
            }
            let n_tensors = read_u64(&mut r)?;
            let n_kv = read_u64(&mut r)?;

            let mut align = 32u64;
            for _ in 0..n_kv {
                let k = read_string(&mut r, 4096)?;
                let vt = read_u32(&mut r)?;
                let v = read_value(&mut r, vt, &k)?;
                if k == "general.alignment" {
                    if let Some(a) = v.as_u64() {
                        if a > 0 {
                            align = a;
                        }
                    }
                }
                if shard_idx == 0 || !kv.contains_key(&k) {
                    kv.insert(k, v);
                }
            }

            let mut shard_tensors = Vec::with_capacity(n_tensors as usize);
            for _ in 0..n_tensors {
                let name = read_string(&mut r, 4096)?;
                let n_dims = read_u32(&mut r)? as usize;
                let mut dims = Vec::with_capacity(n_dims);
                for _ in 0..n_dims {
                    dims.push(read_u64(&mut r)? as usize);
                }
                let raw_type = read_u32(&mut r)?;
                let rel_offset = read_u64(&mut r)?;
                let quant = QuantType::from_u32(raw_type);
                let byte_len = QuantType::bytes_for_unknown(raw_type, &dims).unwrap_or(0);
                shard_tensors.push((name, dims, raw_type, quant, rel_offset, byte_len));
            }

            let header_end = r.stream_position().map_err(|e| e.to_string())?;
            let data_start = (header_end + align - 1) / align * align;

            for (name, dims, raw_type, quant, rel_offset, mut byte_len) in shard_tensors {
                let file_offset = data_start.saturating_add(rel_offset);
                if byte_len == 0 && file_len > file_offset {
                    byte_len = file_len - file_offset;
                }
                total_tensor_bytes = total_tensor_bytes.saturating_add(byte_len);
                let idx = tensors.len();
                tensor_map.insert(name.clone(), idx);
                tensors.push(TensorInfo {
                    name,
                    dims,
                    raw_type,
                    quant,
                    shard_idx,
                    file_offset,
                    byte_len,
                });
            }
        }

        Ok(Self {
            version,
            shard_paths,
            kv,
            tensors,
            tensor_map,
            total_tensor_bytes,
        })
    }

    pub fn arch(&self) -> &str {
        self.kv
            .get("general.architecture")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown")
    }

    pub fn model_name(&self) -> &str {
        self.kv
            .get("general.name")
            .and_then(|v| v.as_str())
            .unwrap_or("unnamed")
    }

    pub fn get_u64(&self, key: &str) -> Option<u64> {
        self.kv.get(key).and_then(|v| v.as_u64())
    }

    pub fn get_usize(&self, key: &str) -> Option<usize> {
        self.kv.get(key).and_then(|v| v.as_usize())
    }

    pub fn get_f32(&self, key: &str) -> Option<f32> {
        self.kv.get(key).and_then(|v| v.as_f32())
    }

    pub fn get_bool(&self, key: &str) -> Option<bool> {
        self.kv.get(key).and_then(|v| v.as_bool())
    }

    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.kv.get(key).and_then(|v| v.as_str())
    }

    pub fn get_arch_usize(&self, suffix: &str) -> Option<usize> {
        self.get_usize(&format!("{}.{}", self.arch(), suffix))
    }

    pub fn get_arch_f32(&self, suffix: &str) -> Option<f32> {
        self.get_f32(&format!("{}.{}", self.arch(), suffix))
    }

    pub fn get_arch_bool(&self, suffix: &str) -> Option<bool> {
        self.get_bool(&format!("{}.{}", self.arch(), suffix))
    }

    pub fn get_arch_f32_vec(&self, suffix: &str) -> Option<Vec<f32>> {
        self.kv
            .get(&format!("{}.{}", self.arch(), suffix))
            .and_then(|v| v.as_f32_vec())
    }

    pub fn get_arch_i32_vec(&self, suffix: &str) -> Option<Vec<i32>> {
        self.kv
            .get(&format!("{}.{}", self.arch(), suffix))
            .and_then(|v| v.as_i32_vec())
    }

    pub fn get_arch_u64_vec(&self, suffix: &str) -> Option<Vec<u64>> {
        self.kv
            .get(&format!("{}.{}", self.arch(), suffix))
            .and_then(|v| v.as_u64_vec())
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensor_map.get(name).map(|&i| &self.tensors[i])
    }

    pub fn require_tensor(&self, name: &str) -> Result<&TensorInfo, String> {
        self.tensor(name)
            .ok_or_else(|| format!("missing required GGUF tensor '{name}'"))
    }

    pub fn quant_histogram(&self) -> Vec<(String, usize, u64)> {
        let mut map: HashMap<u32, (usize, u64)> = HashMap::new();
        for t in &self.tensors {
            let e = map.entry(t.raw_type).or_insert((0, 0));
            e.0 += 1;
            e.1 += t.byte_len;
        }
        let mut out: Vec<(String, usize, u64)> = map
            .into_iter()
            .map(|(ty, (cnt, bytes))| {
                let nm = QuantType::from_u32(ty)
                    .map(|q| q.name().to_string())
                    .unwrap_or_else(|| format!("TYPE_{ty}"));
                (nm, cnt, bytes)
            })
            .collect();
        out.sort_by(|a, b| b.2.cmp(&a.2));
        out
    }

    /// Estimate trunk vs MoE expert tensor bytes (used by `inspect` and low-RAM tier planner).
    pub fn split_trunk_and_experts(&self) -> (u64, u64, usize, u64) {
        let mut trunk = 0u64;
        let mut expert_total = 0u64;
        let n_expert = self.get_arch_usize("expert_count").unwrap_or(0);
        let mut per_layer_expert_sum: HashMap<String, u64> = HashMap::new();

        for t in &self.tensors {
            let is_exp = t.name.contains("_exps.") || t.name == "per_layer_token_embd.weight";
            if is_exp {
                expert_total += t.byte_len;
                if t.name.contains("_exps.") && n_expert > 0 {
                    if let Some(rest) = t.name.strip_prefix("blk.") {
                        if let Some(dot) = rest.find('.') {
                            let lkey = rest[..dot].to_string();
                            *per_layer_expert_sum.entry(lkey).or_insert(0) += t.byte_len;
                        }
                    }
                }
            } else {
                trunk += t.byte_len;
            }
        }
        let total_experts = if n_expert > 0 {
            let expert_layers = per_layer_expert_sum.len();
            expert_layers * n_expert
        } else {
            0
        };
        let slot_bytes = if total_experts > 0 {
            let max_layer: u64 = per_layer_expert_sum.values().copied().max().unwrap_or(0);
            max_layer.div_ceil(n_expert as u64)
        } else {
            0
        };
        (trunk, expert_total, total_experts, slot_bytes)
    }
}
