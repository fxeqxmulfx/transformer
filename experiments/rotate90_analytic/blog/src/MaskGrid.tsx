import { useId, useState } from "react";

type NormSite = readonly [bit: number, label: string];

// Keep the sites and axes aligned with src/sweep.rs and src/sweep/depth.rs.
const depths = [128, 256, 512] as const;
const activations = [
  { name: "ReLU", bit: 0 },
  { name: "SiLU", bit: 4096 },
] as const;
const operandSites: readonly NormSite[] = [
  [1, "Numerator embedding"],
  [2, "Denominator embedding"],
];
const inputSites: readonly NormSite[] = [[2048, "Combined operand embedding"]];
const ffnSites: readonly NormSite[] = [
  [4, "FFN input before Up"],
  [16, "After Up, before activation"],
  [32, "After activation, before Down"],
  [512, "After Down, before gain"],
  [8192, "After residual gain"],
];
const skipAndSumSites: readonly NormSite[] = [
  [8, "Skip before addition"],
  [1024, "After residual addition"],
];
const readoutSites: readonly NormSite[] = [
  [64, "Final hidden state"],
  [128, "Class embeddings"],
  [256, "Logits"],
];
const masksPerPair = 2 ** (inputSites.length + ffnSites.length + skipAndSumSites.length + readoutSites.length);
const totalConfigurations = masksPerPair * depths.length * activations.length;
const format = new Intl.NumberFormat("en");

function NormSwitches({ sites, bits, toggle }: {
  sites: readonly NormSite[];
  bits: number;
  toggle: (bit: number) => void;
}) {
  return sites.map(([bit, name]) => (
    <label className="mask-site" key={bit}>
      <input type="checkbox" checked={Boolean(bits & bit)} onChange={() => toggle(bit)} />
      <span>{name}</span>
      <code>{bit}</code>
    </label>
  ));
}

export function MaskGrid() {
  const id = useId();
  const [depth, setDepth] = useState<(typeof depths)[number]>(256);
  const [activation, setActivation] = useState<(typeof activations)[number]>(activations[0]);
  const [bits, setBits] = useState(0);
  const toggle = (bit: number) => setBits((previous) => previous ^ bit);

  return (
    <div className="mask-grid" role="region" aria-label="Projected normalization grid">
      <div className="mask-toolbar">
        <fieldset className="mask-axis">
          <legend>Depth</legend>
          {depths.map((layers) => (
            <label key={layers}>
              <input type="radio" name={`${id}-depth`} checked={depth === layers} onChange={() => setDepth(layers)} />
              <span>{layers}</span>
            </label>
          ))}
        </fieldset>
        <fieldset className="mask-axis">
          <legend>Activation</legend>
          {activations.map((option) => (
            <label key={option.name}>
              <input
                type="radio"
                name={`${id}-activation`}
                checked={activation === option}
                onChange={() => setActivation(option)}
              />
              <span>{option.name}{option.bit > 0 && <code>+{option.bit}</code>}</span>
            </label>
          ))}
        </fieldset>
        <output className="mask-id">
          <span>Mask ID</span>
          <strong>{bits | activation.bit}</strong>
          <small>{depth} layers · {activation.name}</small>
        </output>
      </div>

      <fieldset className="mask-group">
        <legend>Model input</legend>
        <div className="mask-sites">
          {operandSites.map(([bit, name]) => (
            <div className="mask-site mask-site-fixed" key={bit}>
              <span>{name}<small>Fixed off</small></span>
              <code>{bit}</code>
            </div>
          ))}
          <NormSwitches sites={inputSites} bits={bits} toggle={toggle} />
        </div>
      </fieldset>

      <fieldset className="mask-group">
        <legend>Residual block</legend>
        <div className="mask-branches">
          <div>
            <h3>FFN branch</h3>
            <NormSwitches sites={ffnSites} bits={bits} toggle={toggle} />
          </div>
          <div>
            <h3>Skip and sum</h3>
            <NormSwitches sites={skipAndSumSites} bits={bits} toggle={toggle} />
          </div>
        </div>
      </fieldset>

      <fieldset className="mask-group">
        <legend>Readout</legend>
        <div className="mask-sites">
          <NormSwitches sites={readoutSites} bits={bits} toggle={toggle} />
        </div>
      </fieldset>

      <div className="mask-summary">
        <p><strong>{format.format(masksPerPair)}</strong> masks per depth and activation</p>
        <p><strong>{format.format(totalConfigurations)}</strong> configurations in the sweep</p>
        <p>Seed 11 · FFN width 64 · Default cap 1,000 updates per mask</p>
      </div>
    </div>
  );
}
