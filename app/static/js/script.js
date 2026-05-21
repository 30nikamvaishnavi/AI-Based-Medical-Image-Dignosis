// Script for the file input to display file name dynamically
document.getElementById('file-upload').addEventListener('change', function(e) {
    const fileName = e.target.files[0] ? e.target.files[0].name : '';
    document.getElementById('file-name-display').textContent = fileName;
});
