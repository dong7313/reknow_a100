import os
import zipfile


def zip_folder(folder_path, output_zip):
    """
    打包文件夹为 ZIP 文件，并排除以指定前缀开头的文件夹

    :param folder_path: 要打包的文件夹路径
    :param output_zip: 输出 ZIP 文件的路径
    """
    with zipfile.ZipFile(output_zip, 'w', zipfile.ZIP_DEFLATED) as zipf:
        # 遍历文件夹
        for root, dirs, files in os.walk(folder_path):
            # 排除以特定前缀开头的文件夹
            dirs[:] = [d for d in dirs if not d.startswith("log")]
            dirs[:] = [d for d in dirs if not d.startswith("saved")]
            dirs[:] = [d for d in dirs if not d.startswith(output_zip)]
            for file in files:
                # 获取文件的完整路径
                file_path = os.path.join(root, file)
                # 计算相对于文件夹的路径，写入 ZIP
                arcname = os.path.relpath(file_path, folder_path)
                zipf.write(file_path, arcname)


def main():
    output_zip_file = "comp_exp.zip"  # 输出的 ZIP 文件名
    zip_folder("./exp/", output_zip_file)

    print(f"打包完成，生成 ZIP 文件为：{output_zip_file}")


if __name__ == '__main__':
    main()
