//! Zero-dependency procedural macros for `njvm-gpu`.
//!
//! - `#[gpu_kernel(workgroup = [64, 1, 1])]`:
//!   1. Expands `Buffer<T>` / `BufferMut<T>` parameters into the `(ptr, len)` device C-ABI
//!      and places the kernel in `.njvm.gpu.kernel.XxYxZ` so `cg_njvm` + NJVM embed a
//!      single-platform shader descriptor (`__njvm_gpu_desc_<sym>`) into `.rodata`.
//!   2. Generates a zero-sized host companion type `enum <name> {}` providing
//!      `<name>::dispatch([gx, gy, gz], ...)` accepting `&[T]`/`&mut [T]` (auto H2D/D2H)
//!      or device-resident `&GpuBuf<T>` / `&mut GpuBuf<T>`, plus `WORKGROUP_SIZE` and `desc()`.
//! - `#[gpu_shared]`: places a `static` in `.njvm.gpu.shared` for workgroup-shared memory.

extern crate proc_macro;

use proc_macro::{Delimiter, Group, Ident, Literal, Punct, Spacing, Span, TokenStream, TokenTree};
use std::fmt::Write as _;

#[proc_macro_attribute]
pub fn gpu_shared(_attr: TokenStream, item: TokenStream) -> TokenStream {
    let mut out = r#"#[unsafe(link_section = ".njvm.gpu.shared")]"#.parse::<TokenStream>().unwrap();
    out.extend(item);
    out
}

#[proc_macro_attribute]
pub fn gpu_kernel(attr: TokenStream, item: TokenStream) -> TokenStream {
    let (wx, wy, wz) = match parse_workgroup_size(attr) {
        Ok(dims) => dims,
        Err(msg) => return compile_error(&msg),
    };

    match expand_gpu_kernel(item, wx, wy, wz) {
        Ok(ts) => ts,
        Err(msg) => compile_error(&msg),
    }
}

fn compile_error(msg: &str) -> TokenStream {
    let mut s = String::new();
    let _ = write!(s, "compile_error!({msg:?});");
    s.parse().unwrap_or_default()
}

fn parse_workgroup_size(attr: TokenStream) -> Result<(u32, u32, u32), String> {
    let tokens: Vec<TokenTree> = attr.into_iter().collect();
    if tokens.is_empty() {
        return Ok((1, 1, 1));
    }
    // Accept:
    //   workgroup = [x, y, z]
    //   workgroup_size = [x, y, z]
    //   workgroup = x
    //   [x, y, z]
    let rhs = if let Some(TokenTree::Ident(id)) = tokens.first() {
        let name = id.to_string();
        if name != "workgroup" && name != "workgroup_size" {
            return Err(format!(
                "expected `workgroup = [x, y, z]` or `workgroup_size = [x, y, z]`, got `{name}`"
            ));
        }
        match tokens.get(1) {
            Some(TokenTree::Punct(p)) if p.as_char() == '=' => &tokens[2..],
            _ => return Err("expected `=` after `workgroup`".into()),
        }
    } else {
        &tokens[..]
    };

    match rhs {
        [TokenTree::Group(g)] if g.delimiter() == Delimiter::Bracket => {
            let inner: Vec<TokenTree> = g.stream().into_iter().collect();
            let mut nums = Vec::new();
            for tok in inner {
                match tok {
                    TokenTree::Literal(lit) => {
                        let n: u32 = lit
                            .to_string()
                            .parse()
                            .map_err(|_| format!("invalid workgroup dimension: {lit}"))?;
                        nums.push(n.max(1));
                    }
                    TokenTree::Punct(p) if p.as_char() == ',' => {}
                    other => return Err(format!("unexpected token in workgroup size: {other}")),
                }
            }
            match nums.as_slice() {
                [x] => Ok((*x, 1, 1)),
                [x, y] => Ok((*x, *y, 1)),
                [x, y, z] => Ok((*x, *y, *z)),
                _ => Err("workgroup size must have 1 to 3 dimensions".into()),
            }
        }
        [TokenTree::Literal(lit)] => {
            let x: u32 = lit
                .to_string()
                .parse()
                .map_err(|_| format!("invalid workgroup dimension: {lit}"))?;
            Ok((x.max(1), 1, 1))
        }
        _ => Err("expected `[x, y, z]` or integer literal for workgroup size".into()),
    }
}

struct ParsedParam {
    is_mut: bool,
    name: Ident,
    ty_tokens: Vec<TokenTree>,
}

enum BufferKind {
    Const(TokenStream),
    Mut(TokenStream),
}

fn split_params(stream: TokenStream) -> Result<Vec<ParsedParam>, String> {
    let tokens: Vec<TokenTree> = stream.into_iter().collect();
    let mut params = Vec::new();
    let mut start = 0;
    let mut angle_depth = 0usize;
    let mut raw_params = Vec::new();

    for (i, tok) in tokens.iter().enumerate() {
        match tok {
            TokenTree::Punct(p) if p.as_char() == '<' => angle_depth += 1,
            TokenTree::Punct(p) if p.as_char() == '>' => {
                angle_depth = angle_depth.saturating_sub(1)
            }
            TokenTree::Punct(p) if p.as_char() == ',' && angle_depth == 0 => {
                if start < i {
                    raw_params.push(&tokens[start..i]);
                }
                start = i + 1;
            }
            _ => {}
        }
    }
    if start < tokens.len() {
        raw_params.push(&tokens[start..]);
    }

    for rp in raw_params {
        let mut idx = 0;
        let is_mut = matches!(rp.get(idx), Some(TokenTree::Ident(id)) if id.to_string() == "mut");
        if is_mut {
            idx += 1;
        }
        let name = match rp.get(idx) {
            Some(TokenTree::Ident(id)) => id.clone(),
            _ => return Err("expected parameter identifier in #[gpu_kernel]".into()),
        };
        idx += 1;
        match rp.get(idx) {
            Some(TokenTree::Punct(p)) if p.as_char() == ':' => idx += 1,
            _ => return Err(format!("expected `:` after parameter `{name}`")),
        }
        let ty_tokens = rp[idx..].to_vec();
        if ty_tokens.is_empty() {
            return Err(format!("missing type for parameter `{name}`"));
        }
        params.push(ParsedParam {
            is_mut,
            name,
            ty_tokens,
        });
    }
    Ok(params)
}

fn detect_buffer_kind(ty_tokens: &[TokenTree]) -> Option<BufferKind> {
    // Match `Buffer<T>`, `BufferMut<T>`, `njvm_gpu::Buffer<T>`, `::njvm_gpu::BufferMut<T>`, etc.
    let mut i = 0;
    while i < ty_tokens.len() {
        if let TokenTree::Ident(id) = &ty_tokens[i] {
            let name = id.to_string();
            if (name == "Buffer" || name == "BufferMut")
                && matches!(ty_tokens.get(i + 1), Some(TokenTree::Punct(p)) if p.as_char() == '<')
            {
                let mut depth = 0usize;
                let mut inner = TokenStream::new();
                let mut j = i + 1;
                while j < ty_tokens.len() {
                    let t = &ty_tokens[j];
                    if let TokenTree::Punct(p) = t {
                        if p.as_char() == '<' {
                            depth += 1;
                            if depth == 1 {
                                j += 1;
                                continue;
                            }
                        } else if p.as_char() == '>' {
                            depth = depth.saturating_sub(1);
                            if depth == 0 {
                                return if name == "Buffer" {
                                    Some(BufferKind::Const(inner))
                                } else {
                                    Some(BufferKind::Mut(inner))
                                };
                            }
                        }
                    }
                    inner.extend(std::iter::once(t.clone()));
                    j += 1;
                }
            }
        }
        i += 1;
    }
    None
}

fn extract_visibility(prefix: &[TokenTree]) -> TokenStream {
    let mut vis = TokenStream::new();
    let mut i = 0;
    while i < prefix.len() {
        match &prefix[i] {
            TokenTree::Punct(p) if p.as_char() == '#' => {
                // Skip #[...] attribute
                i += 2;
            }
            TokenTree::Ident(id) if id.to_string() == "pub" => {
                vis.extend(std::iter::once(prefix[i].clone()));
                if let Some(TokenTree::Group(g)) = prefix.get(i + 1) {
                    if g.delimiter() == Delimiter::Parenthesis {
                        vis.extend(std::iter::once(prefix[i + 1].clone()));
                        i += 2;
                        continue;
                    }
                }
                i += 1;
            }
            _ => {
                i += 1;
            }
        }
    }
    vis
}

fn expand_gpu_kernel(item: TokenStream, wx: u32, wy: u32, wz: u32) -> Result<TokenStream, String> {
    let tokens: Vec<TokenTree> = item.into_iter().collect();
    let fn_pos = tokens
        .iter()
        .position(|t| matches!(t, TokenTree::Ident(id) if id.to_string() == "fn"))
        .ok_or_else(|| "#[gpu_kernel] can only be applied to a function".to_string())?;

    // Collect any leading attributes/visibility before `fn`.
    let prefix = &tokens[..fn_pos];
    let vis_tokens = extract_visibility(prefix);
    let fn_name = match tokens.get(fn_pos + 1) {
        Some(TokenTree::Ident(id)) => id.clone(),
        _ => return Err("expected function name after `fn`".into()),
    };
    let params_group = match tokens.get(fn_pos + 2) {
        Some(TokenTree::Group(g)) if g.delimiter() == Delimiter::Parenthesis => g,
        _ => return Err("expected parameter list `(...)`".into()),
    };
    let body_group = tokens
        .get(fn_pos + 3)
        .and_then(|t| match t {
            TokenTree::Group(g) if g.delimiter() == Delimiter::Brace => Some(g),
            _ => None,
        })
        .ok_or_else(|| {
            "expected function body `{ ... }` (return types are not supported on GPU kernels)"
                .to_string()
        })?;

    let params = split_params(params_group.stream())?;

    let mut abi_params = TokenStream::new();
    let mut bindings = TokenStream::new();
    let mut dispatch_lifetimes: Vec<String> = Vec::new();
    let mut dispatch_params = "grid: [u32; 3]".parse::<TokenStream>().unwrap();
    let mut dispatch_prep = TokenStream::new();
    let mut dispatch_finish = TokenStream::new();

    for (idx, p) in params.iter().enumerate() {
        if idx > 0 {
            abi_params.extend(std::iter::once(TokenTree::Punct(Punct::new(
                ',',
                Spacing::Alone,
            ))));
        }
        dispatch_params.extend(std::iter::once(TokenTree::Punct(Punct::new(
            ',',
            Spacing::Alone,
        ))));

        let pname = &p.name;
        match detect_buffer_kind(&p.ty_tokens) {
            Some(BufferKind::Const(inner_ty)) => {
                let ptr_name = Ident::new(&format!("__njvm_ptr_{pname}"), Span::call_site());
                let len_name = Ident::new(&format!("__njvm_len_{pname}"), Span::call_site());
                abi_params.extend(
                    format!("{ptr_name}: *const {inner_ty}, {len_name}: u32")
                        .parse::<TokenStream>()
                        .unwrap(),
                );
                let mut_kw = if p.is_mut { "mut " } else { "" };
                bindings.extend(
                    format!(
                        "let {mut_kw}{pname}: ::njvm_gpu::Buffer<{inner_ty}> = unsafe {{ ::njvm_gpu::Buffer::from_raw_parts({ptr_name}, {len_name} as usize) }};"
                    )
                    .parse::<TokenStream>()
                    .unwrap(),
                );

                // Host dispatch parameter + H2D/pass-through guard
                dispatch_params.extend(std::iter::once(TokenTree::Ident(pname.clone())));
                dispatch_params.extend(
                    format!(": impl ::njvm_gpu::IntoBufferArg<{inner_ty}>")
                        .parse::<TokenStream>()
                        .unwrap(),
                );
                dispatch_prep.extend(
                    format!(
                        "let __njvm_guard_{idx} = ::njvm_gpu::IntoBufferArg::<{inner_ty}>::prepare_read({pname})?;
                         __njvm_packer.push_u64(__njvm_guard_{idx}.device_addr())?;
                         __njvm_packer.push_u32(__njvm_guard_{idx}.len())?;"
                    )
                    .parse::<TokenStream>()
                    .unwrap(),
                );
            }
            Some(BufferKind::Mut(inner_ty)) => {
                let ptr_name = Ident::new(&format!("__njvm_ptr_{pname}"), Span::call_site());
                let len_name = Ident::new(&format!("__njvm_len_{pname}"), Span::call_site());
                abi_params.extend(
                    format!("{ptr_name}: *mut {inner_ty}, {len_name}: u32")
                        .parse::<TokenStream>()
                        .unwrap(),
                );
                let mut_kw = if p.is_mut { "mut " } else { "" };
                bindings.extend(
                    format!(
                        "let {mut_kw}{pname}: ::njvm_gpu::BufferMut<{inner_ty}> = unsafe {{ ::njvm_gpu::BufferMut::from_raw_parts({ptr_name}, {len_name} as usize) }};"
                    )
                    .parse::<TokenStream>()
                    .unwrap(),
                );

                // Host dispatch parameter + H2D/D2H or pass-through guard
                let lt = format!("'__njvm_{idx}");
                dispatch_lifetimes.push(lt.clone());
                dispatch_params.extend(std::iter::once(TokenTree::Ident(pname.clone())));
                dispatch_params.extend(
                    format!(": impl ::njvm_gpu::IntoBufferMutArg<{lt}, {inner_ty}>")
                        .parse::<TokenStream>()
                        .unwrap(),
                );
                dispatch_prep.extend(
                    format!(
                        "let __njvm_guard_{idx} = ::njvm_gpu::IntoBufferMutArg::<{lt}, {inner_ty}>::prepare_write({pname})?;
                         __njvm_packer.push_u64(__njvm_guard_{idx}.device_addr())?;
                         __njvm_packer.push_u32(__njvm_guard_{idx}.len())?;"
                    )
                    .parse::<TokenStream>()
                    .unwrap(),
                );
                dispatch_finish.extend(
                    format!("__njvm_guard_{idx}.finish()?;"
                    )
                    .parse::<TokenStream>()
                    .unwrap(),
                );
            }
            None => {
                if p.is_mut {
                    abi_params.extend("mut ".parse::<TokenStream>().unwrap());
                }
                abi_params.extend(std::iter::once(TokenTree::Ident(pname.clone())));
                abi_params.extend(std::iter::once(TokenTree::Punct(Punct::new(
                    ':',
                    Spacing::Alone,
                ))));
                abi_params.extend(p.ty_tokens.iter().cloned());

                dispatch_params.extend(std::iter::once(TokenTree::Ident(pname.clone())));
                dispatch_params.extend(std::iter::once(TokenTree::Punct(Punct::new(
                    ':',
                    Spacing::Alone,
                ))));
                dispatch_params.extend(p.ty_tokens.iter().cloned());
                dispatch_prep.extend(
                    format!("::njvm_gpu::KernelScalar::pack({pname}, &mut __njvm_packer)?;"
                    )
                    .parse::<TokenStream>()
                    .unwrap(),
                );
            }
        }
    }

    let mut inner_body = bindings;
    inner_body.extend(body_group.stream());

    let section = format!(".njvm.gpu.kernel.{wx}x{wy}x{wz}");
    let desc_link_name = format!("__njvm_gpu_desc_{fn_name}");

    let mut out = TokenStream::new();
    // 1. Device kernel function symbol (compiled to SPIR-V/MSL and embedded into .rodata by NJVM).
    out.extend(
        format!("#[allow(dead_code)] #[unsafe(no_mangle)] #[unsafe(link_section = {section:?})] ")
            .parse::<TokenStream>()
            .unwrap(),
    );
    out.extend(prefix.iter().cloned());
    out.extend(r#"extern "C" fn "#.parse::<TokenStream>().unwrap());
    out.extend(std::iter::once(TokenTree::Ident(fn_name.clone())));
    out.extend(std::iter::once(TokenTree::Group(Group::new(
        Delimiter::Parenthesis,
        abi_params,
    ))));
    out.extend(std::iter::once(TokenTree::Group(Group::new(
        Delimiter::Brace,
        inner_body,
    ))));

    // 2. Host companion type `enum <fn_name> {}` providing `<fn_name>::dispatch([gx, gy, gz], ...)`.
    out.extend(
        "#[allow(non_camel_case_types, dead_code)] "
            .parse::<TokenStream>()
            .unwrap(),
    );
    out.extend(vis_tokens);
    out.extend("enum ".parse::<TokenStream>().unwrap());
    out.extend(std::iter::once(TokenTree::Ident(fn_name.clone())));
    out.extend(std::iter::once(TokenTree::Group(Group::new(
        Delimiter::Brace,
        TokenStream::new(),
    ))));

    let mut dispatch_body = TokenStream::new();
    dispatch_body.extend(
        "let mut __njvm_packer = ::njvm_gpu::ParamPacker::new();"
            .parse::<TokenStream>()
            .unwrap(),
    );
    dispatch_body.extend(dispatch_prep);
    dispatch_body.extend(
        "::njvm_gpu::dispatch_raw(Self::desc(), grid, __njvm_packer.as_bytes())?;"
            .parse::<TokenStream>()
            .unwrap(),
    );
    dispatch_body.extend(dispatch_finish);
    dispatch_body.extend(
        "core::result::Result::Ok(())"
            .parse::<TokenStream>()
            .unwrap(),
    );

    let mut impl_body = TokenStream::new();
    impl_body.extend(
        format!(
            r#"#[allow(dead_code)] pub const WORKGROUP_SIZE: [u32; 3] = [{wx}u32, {wy}u32, {wz}u32];
             #[allow(dead_code)] #[inline(always)] pub fn desc() -> *const ::njvm_gpu::rt::RawGpuDesc {{
                 unsafe extern "C" {{
                     #[link_name = {desc_link_name:?}]
                     static __njvm_desc: ::njvm_gpu::rt::RawGpuDesc;
                 }}
                 core::ptr::addr_of!(__njvm_desc)
             }}
             #[allow(dead_code, unused_mut)] #[inline] pub fn dispatch"#
        )
        .parse::<TokenStream>()
        .unwrap(),
    );
    if !dispatch_lifetimes.is_empty() {
        let lt_generics = format!("<{}>", dispatch_lifetimes.join(", "));
        impl_body.extend(lt_generics.parse::<TokenStream>().unwrap());
    }
    impl_body.extend(std::iter::once(TokenTree::Group(Group::new(
        Delimiter::Parenthesis,
        dispatch_params,
    ))));
    impl_body.extend(
        "-> core::result::Result<(), ::njvm_gpu::GpuError>"
            .parse::<TokenStream>()
            .unwrap(),
    );
    impl_body.extend(std::iter::once(TokenTree::Group(Group::new(
        Delimiter::Brace,
        dispatch_body,
    ))));

    out.extend("impl ".parse::<TokenStream>().unwrap());
    out.extend(std::iter::once(TokenTree::Ident(fn_name)));
    out.extend(std::iter::once(TokenTree::Group(Group::new(
        Delimiter::Brace,
        impl_body,
    ))));

    let _ = Literal::u32_unsuffixed;
    Ok(out)
}
