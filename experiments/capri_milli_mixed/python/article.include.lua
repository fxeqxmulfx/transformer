-- A code block of article.ru.md with include="path" gets the text of that file, beside the article,
-- so the PDF lists the file as it is when built instead of a copy that could drift from it.
local here = pandoc.path.directory(PANDOC_STATE.input_files[1] or ".")

function CodeBlock(block)
  local path = block.attributes.include
  if not path then
    return nil
  end
  local file = assert(io.open(pandoc.path.join({ here, path }), "r"))
  block.text = file:read("a"):gsub("\n$", "")
  file:close()
  block.attributes.include = nil
  return block
end
