//! Tests of the services a module provides (`[[provides.service]]`,
//! D-029). A module of any type may have some: these come on top of the
//! suite of its type.

use std::sync::Arc;

use fem_host::plugs::{array, vector};
use fem_host::{CallSpec, FnService};
use fem_ids::{Category, codes};
use fem_pxf::PxfObject;
use fem_schema::generated::manifest::Service;
use fem_schema::iface::PortType;
use serde_json::{Map, Value, json};

use crate::ctx::{Ctx, R, Rig, contract, ensure, fail, innermost, skip};
use crate::{Level, Test};

/// `conform.service.*`.
pub const TESTS: &[Test] = &[
    Test {
        id: "conform.service.001",
        purpose: "Every provided service answers with the outputs of its signature",
        level: Level::Basic,
        needs: provides,
        expects: codes::HOST_PORT_TYPE,
        causes: "An output has another name or type than [[provides.service]] says, or an array of it has no unit.",
        run: signature,
    },
    Test {
        id: "conform.service.002",
        purpose: "A service refuses arguments of the wrong type with a code of the catalog",
        level: Level::Basic,
        needs: provides,
        expects: codes::CONFORMANCE_CONTRACT,
        causes: "The service crashes on a missing input, or answers without having it.",
        run: refusal,
    },
    Test {
        id: "conform.service.003",
        purpose: "A service works when it is called from inside another call, up to the nesting limit",
        level: Level::Basic,
        needs: provides,
        expects: codes::HOST_NESTING_DEPTH,
        causes: "The service calls itself through another module, or swallows the error of a call that would nest too deep.",
        run: nested,
    },
];

/// Calls every service once, for the common tests of a provider.
pub(super) fn call_all(cx: &Ctx, rig: &Rig) -> R {
    rig.host.register_module_services(rig.id)?;
    for s in provided(cx) {
        if let Some((args, objects)) = arguments(rig, &s)? {
            let _ = rig.host.call_service_with(s.name.as_str(), args, objects);
        }
    }
    Ok(())
}

fn provided(cx: &Ctx) -> Vec<Service> {
    let p = cx.module.manifest.provides.as_ref();
    p.map(|p| p.service.clone()).unwrap_or_default()
}

fn provides(cx: &Ctx) -> Result<(), String> {
    match provided(cx).is_empty() {
        true => Err("the module provides no services".into()),
        false => Ok(()),
    }
}

/// Arguments made up from the signature: arrays of three numbers and plain
/// scalars. `None` when an input has a type that cannot be made up.
fn arguments(rig: &Rig, s: &Service) -> R<Option<(Value, Vec<Arc<PxfObject>>)>> {
    let (mut args, mut objects) = (Map::new(), vec![]);
    let mut names: Vec<_> = s.inputs.iter().collect();
    names.sort();
    for (k, t) in names {
        let ty = PortType::parse(t);
        if ty.optional {
            continue;
        }
        let numbers = [0.25, 0.5, 0.75];
        let object = if ty.accepts("Array") {
            array(rig.alloc(), &[3], &numbers)?
        } else if ty.accepts("Vector") {
            vector(rig.alloc(), &numbers)?
        } else {
            let v = match t.as_str() {
                "number" => json!(0.5),
                "int" => json!(1),
                "string" => json!("x"),
                "bool" => json!(true),
                _ => return Ok(None),
            };
            args.insert(k.clone(), v);
            continue;
        };
        objects.push(Arc::new(object));
        args.insert(k.clone(), json!(format!("obj:{}", objects.len())));
    }
    Ok(Some((args.into(), objects)))
}

/// Whether a module may well refuse the made-up arguments with this error.
pub(super) fn refused(e: &fem_schema::ErrorObject) -> bool {
    let e = innermost(e);
    let kinds = [
        Category::InvalidParams,
        Category::InvalidInput,
        Category::Unsupported,
    ];
    let known = super::cataloged(e.code.as_str());
    known && kinds.contains(&e.category()) && !e.code.starts_with("host.")
}

fn start(cx: &mut Ctx, depth: Option<u32>) -> R<Rig> {
    let params = cx.cases[0].params.clone();
    let rig = cx.rig_with(&params, |hc| {
        if let Some(d) = depth {
            hc.max_depth = d;
        }
    })?;
    rig.host.register_module_services(rig.id)?;
    Ok(rig)
}

fn signature(cx: &mut Ctx) -> R {
    let rig = start(cx, None)?;
    let mut called = 0;
    for s in provided(cx) {
        let Some((args, objects)) = arguments(&rig, &s)? else {
            continue;
        };
        let name = s.name.as_str();
        let (v, objs) = match rig.host.call_service_with(name, args, objects) {
            Ok(r) => r,
            Err(e) if refused(&e) => continue,
            Err(e) => return Err(e.into()),
        };
        called += 1;
        for (port, t) in &s.outputs {
            let ty = PortType::parse(t);
            let out = &v[port];
            if out.is_null() {
                if ty.optional {
                    continue;
                }
                return fail(codes::HOST_PORT_TYPE, format!("{name} returned no {port}"));
            }
            let object = objs
                .iter()
                .find(|(id, _)| out.to_string().contains(id.as_str()));
            if let Some((_, o)) = object {
                if !ty.accepts(o.object_type()) {
                    let m = format!("{port} of {name} is a {}, not {t}", o.object_type());
                    return fail(codes::HOST_PORT_TYPE, m);
                }
            }
        }
    }
    cx.done(rig);
    match called {
        0 => skip("no service took the made-up arguments"),
        _ => Ok(()),
    }
}

fn refusal(cx: &mut Ctx) -> R {
    let rig = start(cx, None)?;
    for s in provided(cx) {
        let needed = s.inputs.values().any(|t| !PortType::parse(t).optional);
        if !needed {
            continue;
        }
        let name = s.name.as_str();
        match rig.host.call_service_with(name, json!({}), vec![]) {
            Ok(_) => return contract(format!("{name} answers without its inputs")),
            Err(e) => {
                let e = innermost(&e);
                let known = super::cataloged(e.code.as_str());
                ensure(known && e.category() != Category::Crash, || {
                    format!("{name} without inputs: {}: {}", e.code.as_str(), e.message)
                })?;
            }
        }
    }
    cx.done(rig);
    Ok(())
}

fn nested(cx: &mut Ctx) -> R {
    // At depth 1 of 1 the service still works, unless it needs one itself.
    for depth in [None, Some(1)] {
        let rig = start(cx, depth)?;
        for s in provided(cx) {
            let Some((args, objects)) = arguments(&rig, &s)? else {
                continue;
            };
            let name = s.name.to_string();
            let (id, op) = (rig.id, name.clone());
            let signature = s.clone();
            let outer = format!("ext.fem.conform.{}", name.replace('.', "_"));
            let ask = move |c: &fem_host::ServiceCtx<'_>, args: Value| {
                let mut spec = CallSpec::run(&op);
                for (k, v) in args.as_object().into_iter().flatten() {
                    match v.as_str().is_some_and(|v| v.starts_with("obj:")) {
                        true => spec = spec.input(k, c.object(v)?),
                        false => spec = spec.param(k, v.clone()),
                    }
                }
                for (k, t) in &signature.outputs {
                    spec = spec.output(k, t);
                }
                c.host.call_nested(c, id, spec).map(|_| Value::Null)
            };
            rig.host.register_service(FnService::new(&outer, ask))?;
            match rig.host.call_service_with(&outer, args, objects) {
                Ok(_) => {}
                Err(e) if refused(&e) => {}
                Err(e) if depth.is_some() => {
                    let code = innermost(&e).code.as_str().to_string();
                    if code != codes::HOST_NESTING_DEPTH.0 {
                        return Err(e.into());
                    }
                }
                Err(e) => return Err(e.into()),
            }
        }
        cx.done(rig);
    }
    Ok(())
}
