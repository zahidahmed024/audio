/** "Where is this voice from" fields: a free-text source and a licence with common suggestions. */

export const LICENSE_SUGGESTIONS = [
  "My own voice",
  "Speaker's written permission",
  "CC BY 4.0",
  "CC BY-SA 4.0",
  "CC BY-NC 4.0",
  "CC0 (public domain)",
];

export interface Origin {
  source: string;
  license: string;
}

export default function VoiceOrigin({ value, onChange, idPrefix }: {
  value: Origin;
  onChange: (o: Origin) => void;
  idPrefix: string;
}) {
  return (
    <>
      <label className="field">
        <span>Licence</span>
        <input list={`${idPrefix}-licences`} value={value.license} maxLength={80} placeholder="For example: My own voice"
          onChange={(e) => onChange({ ...value, license: e.target.value })} />
        <datalist id={`${idPrefix}-licences`}>
          {LICENSE_SUGGESTIONS.map((l) => <option key={l} value={l} />)}
        </datalist>
      </label>
      <label className="field">
        <span>Source</span>
        <input value={value.source} maxLength={300} placeholder="Link, dataset credit or a note"
          onChange={(e) => onChange({ ...value, source: e.target.value })} />
      </label>
    </>
  );
}
