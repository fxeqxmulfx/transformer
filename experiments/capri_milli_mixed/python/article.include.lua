-- A code block of article.ru.md or article.en.md with include="path" gets the text of that file,
-- beside the article, so the PDF lists the file as it is when built instead of a copy that could
-- drift from it. The text is cut at its runs of two or more blank lines, the gaps between top-level
-- definitions and cells, and each piece is set in a minipage, which LaTeX never breaks across pages.
local here = pandoc.path.directory(PANDOC_STATE.input_files[1] or ".")

local function pieces(text)
  local out, start = {}, 1
  while true do
    local gap, after = text:find("\n\n\n+", start)
    if not gap then
      table.insert(out, text:sub(start))
      return out
    end
    table.insert(out, text:sub(start, gap - 1))
    start = after + 1
  end
end

function CodeBlock(block)
  local path = block.attributes.include
  if not path then
    return nil
  end
  local file = assert(io.open(pandoc.path.join({ here, path }), "r"))
  local text = file:read("a"):gsub("\n+$", "")
  file:close()
  block.attributes.include = nil
  local blocks = {}
  for _, piece in ipairs(pieces(text)) do
    table.insert(blocks, pandoc.RawBlock("latex", "\\par\\noindent\\begin{minipage}{\\linewidth}"))
    table.insert(blocks, pandoc.CodeBlock(piece, block.attr))
    table.insert(blocks, pandoc.RawBlock("latex", "\\end{minipage}\\par\\medskip"))
  end
  return blocks
end
