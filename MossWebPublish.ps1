# Puts Release\Web (strict build MossWeb.strict web) on the website: everything except the page lies in a folder named by
# its content, also packed with Brotli, and the page names that folder. The page is written last, the version before
# stays for pages that are still open. Only the moss folder of the site is touched.
param([string]$Target = "C:\inetpub\wwwroot\strict-lang.org\moss")
$ErrorActionPreference = "Stop"
$built = Join-Path $PSScriptRoot "Release\Web"
function Write-Packed([string]$Source, [string]$Packed) {
	New-Item -ItemType Directory -Force (Split-Path $Packed) | Out-Null
	$out = [IO.File]::Create($Packed)
	$brotli = [IO.Compression.BrotliStream]::new($out, [IO.Compression.CompressionLevel]::SmallestSize)
	$bytes = [IO.File]::ReadAllBytes($Source)
	$brotli.Write($bytes, 0, $bytes.Length)
	$brotli.Dispose()
}
function Get-Config([string]$Inner) { "<?xml version=`"1.0`" encoding=`"utf-8`"?>`n<configuration>`n  <system.webServer>`n$Inner`n  </system.webServer>`n</configuration>" }
$packedConfig = Get-Config @'
    <urlCompression doStaticCompression="false" doDynamicCompression="false" />
    <httpProtocol>
      <customHeaders>
        <add name="Content-Encoding" value="br" />
        <add name="Vary" value="Accept-Encoding" />
      </customHeaders>
    </httpProtocol>
'@
$files = @("$built\MossWeb.js", "$built\MossWeb.wasm") + (Get-ChildItem "$PSScriptRoot\Content\MossWeb*").FullName
$hashes = ($files + "$built\MossWeb.html" | ForEach-Object { (Get-FileHash $_).Hash }) -join ""
$version = "v" + [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData([Text.Encoding]::ASCII.GetBytes($hashes))).Substring(0, 12).ToLower()
$folder = Join-Path $Target $version
$older = @(Get-ChildItem $Target -Directory | Where-Object { $_.Name -match '^v[0-9a-f]{12}$' -and $_.Name -ne $version } | Sort-Object CreationTimeUtc -Descending)
New-Item -ItemType Directory -Force "$folder\Content" | Out-Null
foreach ($file in $files) {
	$relative = $file.StartsWith($built) ? (Split-Path $file -Leaf) : "Content\$(Split-Path $file -Leaf)"
	Copy-Item $file "$folder\$relative"
	if ($file -match '\.(js|wasm)$') { Write-Packed $file "$folder\br\$relative" }
}
# a version never changes, so a browser may keep it
Get-Config '    <staticContent><clientCache cacheControlMode="UseMaxAge" cacheControlMaxAge="365.00:00:00" cacheControlCustom="public, immutable" /></staticContent>' | Set-Content "$folder\web.config"
$packedConfig | Set-Content "$folder\br\web.config"
Get-Config @'
    <staticContent>
      <clientCache cacheControlMode="UseMaxAge" cacheControlMaxAge="0.00:00:00" />
    </staticContent>
    <rewrite>
      <rules>
        <rule name="MossWebStats" stopProcessing="true">
          <match url="^stats/(.*)" />
          <action type="Rewrite" url="http://localhost:8790/stats/{R:1}" />
        </rule>
        <rule name="MossWebFolder" stopProcessing="true">
          <match url="^$" />
          <action type="Redirect" url="/moss/MossWeb.html" redirectType="Found" />
        </rule>
        <rule name="MossWebPagePacked" stopProcessing="true">
          <match url="^MossWeb\.html$" />
          <conditions>
            <add input="{HTTP_ACCEPT_ENCODING}" pattern="\bbr\b" />
          </conditions>
          <action type="Rewrite" url="br/MossWeb.html" />
        </rule>
        <rule name="MossWebFilesPacked" stopProcessing="true">
          <match url="^(v[0-9a-f]{12})/(?!br/)(.+\.(js|wasm))$" />
          <conditions>
            <add input="{HTTP_ACCEPT_ENCODING}" pattern="\bbr\b" />
          </conditions>
          <action type="Rewrite" url="{R:1}/br/{R:2}" />
        </rule>
      </rules>
    </rewrite>
'@ | Set-Content "$Target\web.config.new"
$page = [IO.File]::ReadAllText("$built\MossWeb.html")
$named = $page -replace '<html lang="?en"?', "`$0 data-base=`"$version/`"" -replace 'src="?MossWeb\.js"?', "src=`"$version/MossWeb.js`""
if (([regex]::Matches($named, $version)).Count -ne 2) { throw "The page does not name its html or script tag as expected" }
[IO.File]::WriteAllText("$folder\MossWeb.html", $named)
Write-Packed "$folder\MossWeb.html" "$Target\br\MossWeb.html.new"
$packedConfig | Set-Content "$Target\br\web.config"
Move-Item -Force "$Target\br\MossWeb.html.new" "$Target\br\MossWeb.html"
Move-Item -Force "$folder\MossWeb.html" "$Target\MossWeb.html"
Move-Item -Force "$Target\web.config.new" "$Target\web.config"
$older | Select-Object -Skip 1 | Remove-Item -Recurse -Force
"$version is live in $Target"
